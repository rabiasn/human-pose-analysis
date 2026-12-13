// Human interval editing only. The host owns labels, saving and all confirmations.
export function timelineDuration(value) {
  return Number.isFinite(value) && value > 0 ? value : 0;
}

export function timelineFrame(fps) {
  return Number.isFinite(fps) && fps > 0 ? 1 / fps : 0.1;
}

export function timelineTime(value) {
  if (!Number.isFinite(value)) return '—';
  const ms = Math.max(0, Math.round(value * 1000)), seconds = Math.floor(ms / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}.${String(ms % 1000).padStart(3, '0')}`;
}

export function timelineColor(value) {
  return typeof value === 'string' && /^#[0-9a-f]{6}$/i.test(value) ? value : '#4776a2';
}

export function timelineClamp(value, duration) {
  return Math.max(0, Math.min(timelineDuration(duration), Number.isFinite(value) ? value : 0));
}

export function timelineSnap(value, duration, fps) {
  const step = timelineFrame(fps);
  const bounded = timelineClamp(value, duration);
  // The actual file end remains reachable even for a partial final frame.
  if (bounded === 0 || bounded === timelineDuration(duration)) return bounded;
  return timelineClamp(Math.round(bounded / step) * step, duration);
}

export function timelinePoint(clientX, left, width, duration) {
  if (!Number.isFinite(clientX) || !Number.isFinite(left) || !Number.isFinite(width) || width <= 0) return 0;
  return timelineClamp((clientX - left) / width * timelineDuration(duration), duration);
}

export function timelineInterval(a, b, duration, fps) {
  const d = timelineDuration(duration);
  if (!d) return null;
  const minimum = Math.min(d, timelineFrame(fps));
  let start = Math.min(timelineSnap(a, d, fps), timelineSnap(b, d, fps));
  let end = Math.max(timelineSnap(a, d, fps), timelineSnap(b, d, fps));
  if (end - start < minimum) {
    end = Math.min(d, start + minimum);
    start = Math.max(0, Math.min(start, end - minimum));
  }
  return { start_sec: start, end_sec: end };
}

export function timelineResize(selection, edge, value, duration, fps) {
  const d = timelineDuration(duration);
  if (!d || !Number.isFinite(selection.start_sec) || !Number.isFinite(selection.end_sec)) return null;
  // Resize only the chosen boundary; preserve legacy sub-frame timestamps on the other side.
  const base = { start_sec: timelineClamp(selection.start_sec, d), end_sec: timelineClamp(selection.end_sec, d) };
  if (base.start_sec >= base.end_sec) return null;
  const minimum = Math.min(d, timelineFrame(fps)), time = timelineSnap(value, d, fps);
  return edge === 'start'
    ? { start_sec: Math.max(0, Math.min(time, base.end_sec - minimum)), end_sec: base.end_sec }
    : { start_sec: base.start_sec, end_sec: Math.min(d, Math.max(time, base.start_sec + minimum)) };
}

export function timelineTicks(duration, width) {
  const d = timelineDuration(duration);
  if (!d) return [];
  const target = d / Math.max(2, Math.min(1000, Math.floor((Number.isFinite(width) ? width : 500) / 85)));
  const power = 10 ** Math.floor(Math.log10(target));
  const step = [1, 2, 5, 10].map(n => n * power).find(n => n >= target) || 10 * power;
  const ticks = [];
  for (let n = 0; n * step <= d && n < 1001; n++) ticks.push(n * step);
  return ticks;
}

export function timelinePack(records) {
  const ends = [];
  return [...records].sort((a, b) => a.start_sec - b.start_sec || a.end_sec - b.end_sec).map(record => {
    let level = ends.findIndex(end => end <= record.start_sec + 1e-9);
    if (level < 0) level = ends.length;
    ends[level] = record.end_sec;
    return { record, level };
  });
}

/**
 * setData is canonical; this component never saves records.
 * Pointer moves preview locally. onDraft is called only after pointerup (and for
 * keyboard edits). It may be async / return false. onSelect may also be async;
 * the host can refuse an action without losing its draft. Movement assignment
 * belongs to the side panel and can happen after selecting an interval.
 */
export function createAnnotationTimeline(root, callbacks = {}) {
  const make = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text != null) element.textContent = text;
    return element;
  };
  root.classList.add('annotation-timeline');
  const toolbar = make('div', 'atl-toolbar'), heading = make('div'), tools = make('div', 'atl-tools');
  heading.append(make('h3', '', 'Zaman çizelgesi'), make('p', '', 'Çubukta aralık seçin, yan taraftan hareketi belirleyin.'));
  const minus = make('button', '', '−'), zoomLabel = make('output', 'atl-zoom', '1×'), plus = make('button', '', '+'), fit = make('button', '', 'Tümünü göster');
  for (const button of [minus, plus, fit]) button.type = 'button';
  minus.setAttribute('aria-label', 'Zaman çizelgesini uzaklaştır'); plus.setAttribute('aria-label', 'Zaman çizelgesini yakınlaştır');
  tools.append(minus, zoomLabel, plus, fit); toolbar.append(heading, tools);
  const scroll = make('div', 'atl-scroll'); scroll.tabIndex = 0;
  scroll.setAttribute('aria-label', 'Hareket zaman çizelgesi; yakınlaştırınca yatay kaydırabilirsiniz.');
  const canvas = make('div', 'atl-canvas'); scroll.append(canvas);
  const status = make('p', 'atl-status', 'Önce bir video seçin.'); status.setAttribute('role', 'status'); status.setAttribute('aria-live', 'polite');
  root.replaceChildren(toolbar, scroll, status);
  let data = { duration: 0, fps: 0, movements: [], records: [], activeMovementId: null, selection: null, currentTime: 0, disabled: true };
  let zoom = 1, trackWidth = 500, interaction = null, pending = false, destroyed = false, ruler = null;
  const eventCleanups = [];
  const listen = (element, name, listener, options) => {
    element.addEventListener(name, listener, options);
    eventCleanups.push(() => element.removeEventListener(name, listener, options));
  };
  const enabled = () => !destroyed && !data.disabled && !pending && timelineDuration(data.duration) > 0;
  const minimum = () => Math.min(data.duration, timelineFrame(data.fps));
  const percent = value => data.duration ? timelineClamp(value, data.duration) / data.duration * 100 : 0;
  const movementFor = id => data.movements.find(item => item.id === id);
  function labelRange(selection) { return `${timelineTime(selection.start_sec)} – ${timelineTime(selection.end_sec)}`; }
  function place(element, selection) {
    element.style.left = `${percent(selection.start_sec)}%`;
    element.style.width = `${Math.max(0, percent(selection.end_sec) - percent(selection.start_sec))}%`;
    element.title = labelRange(selection);
  }
  function updateClock(value) {
    data.currentTime = timelineClamp(value, data.duration);
    root.style.setProperty('--atl-position', `${percent(data.currentTime)}%`);
    if (ruler) {
      ruler.setAttribute('aria-valuenow', String(data.currentTime));
      ruler.setAttribute('aria-valuetext', timelineTime(data.currentTime));
    }
  }
  function describe() {
    if (!data.duration) return 'Önce bir video seçin.';
    if (data.selection) return `Seçilen aralık: ${labelRange(data.selection)}. Yan taraftan hareketi seçip kaydedin; sınırları sürükleyerek düzeltebilirsiniz.`;
    return 'Aralık seçmek için ortak çubukta sürükleyin. Renkli bir kayda tıklayarak düzenleyebilirsiniz.';
  }
  async function callback(name, value) {
    if (!enabled()) return false;
    const activeHandle = document.activeElement;
    const keepFocus = root.contains(activeHandle) && activeHandle.classList.contains('atl-handle')
      ? { edge: activeHandle.dataset.edge } : null;
    pending = true; root.classList.add('atl-pending');
    try { return await callbacks[name]?.(value); }
    catch (error) { status.textContent = error?.message || 'Aralık seçilemedi. Yeniden deneyin.'; return false; }
    finally {
      pending = false; root.classList.remove('atl-pending');
      if (!destroyed) {
        render();
        // The host can redraw while this callback is pending, when handles are disabled.
        // Restore keyboard focus after that pending state has ended.
        if (keepFocus && root.getBoundingClientRect().width > 0) {
          const handle = [...canvas.querySelectorAll('.atl-handle')].find(item => item.dataset.edge === keepFocus.edge);
          if (handle && !handle.disabled) handle.focus({ preventScroll: true });
        }
      }
    }
  }
  function addPlayhead(parent) {
    const line = make('i', 'atl-playhead'); line.setAttribute('aria-hidden', 'true'); parent.append(line);
  }
  function handleKeyboard(event, selection, edge) {
    if (!enabled() || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
    event.preventDefault(); event.stopPropagation();
    const delta = timelineFrame(data.fps) * (event.shiftKey ? 10 : 1), current = edge === 'start' ? selection.start_sec : selection.end_sec;
    const requested = event.key === 'Home' ? 0 : event.key === 'End' ? data.duration : current + (event.key === 'ArrowRight' ? delta : -delta);
    const interval = timelineResize(selection, edge, requested, data.duration, data.fps);
    if (interval) void callback('onDraft', { ...selection, ...interval });
  }
  function draftBar(selection, movement, level) {
    const bar = make('div', 'atl-selection'); bar.dataset.selection = 'true'; bar.dataset.movement = movement?.id || '';
    bar.style.setProperty('--movement-color', movement ? timelineColor(movement.color) : '#75766f'); bar.style.top = `${8 + level * 26}px`;
    const text = make('span', 'atl-range-text', `${movement?.name || 'Seçilen aralık'} · ${labelRange(selection)}`); bar.append(text); place(bar, selection);
    for (const edge of ['start', 'end']) {
      const button = make('button', `atl-handle atl-handle-${edge}`); button.type = 'button'; button.dataset.edge = edge;
      button.setAttribute('role', 'slider'); button.setAttribute('aria-label', `${movement?.name || 'Seçilen aralık'} ${edge === 'start' ? 'başlangıç' : 'bitiş'} sınırı`);
      button.setAttribute('aria-valuemin', String(edge === 'start' ? 0 : selection.start_sec + minimum()));
      button.setAttribute('aria-valuemax', String(edge === 'end' ? data.duration : selection.end_sec - minimum()));
      button.setAttribute('aria-valuenow', String(edge === 'start' ? selection.start_sec : selection.end_sec));
      button.setAttribute('aria-valuetext', timelineTime(edge === 'start' ? selection.start_sec : selection.end_sec));
      button.disabled = !enabled();
      button.addEventListener('keydown', event => handleKeyboard(event, selection, edge));
      bar.append(button);
    }
    return bar;
  }
  function render() {
    if (destroyed || interaction) return;
    const focused = document.activeElement;
    const focusedHandle = root.contains(focused) && focused.classList.contains('atl-handle')
      ? { edge: focused.dataset.edge } : null;
    const previousScroll = scroll.scrollLeft;
    trackWidth = Math.max(180, scroll.clientWidth - 2) * zoom;
    canvas.style.width = `${trackWidth}px`;
    canvas.replaceChildren();
    const rulerRow = make('div', 'atl-row atl-ruler-row');
    ruler = make('div', 'atl-ruler'); ruler.tabIndex = enabled() ? 0 : -1;
    ruler.setAttribute('role', 'slider'); ruler.setAttribute('aria-label', 'Videoda gidilecek zaman');
    ruler.setAttribute('aria-valuemin', '0'); ruler.setAttribute('aria-valuemax', String(data.duration || 0));
    ruler.setAttribute('aria-disabled', String(!enabled()));
    for (const tick of timelineTicks(data.duration, trackWidth)) {
      const mark = make('span', 'atl-tick', timelineTime(tick).replace(/\.000$/, ''));
      mark.style.left = `${percent(tick)}%`; ruler.append(mark);
    }
    addPlayhead(ruler); rulerRow.append(ruler); canvas.append(rulerRow);
    ruler.addEventListener('pointerdown', event => {
      if (!enabled() || event.button !== 0) return;
      event.preventDefault(); const rect = ruler.getBoundingClientRect();
      callbacks.onSeek?.(timelineSnap(timelinePoint(event.clientX, rect.left, rect.width, data.duration), data.duration, data.fps));
    });
    ruler.addEventListener('keydown', event => {
      if (!enabled() || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return;
      event.preventDefault(); event.stopPropagation();
      const delta = timelineFrame(data.fps) * (event.shiftKey ? 10 : 1);
      const time = event.key === 'Home' ? 0 : event.key === 'End' ? data.duration : data.currentTime + (event.key === 'ArrowRight' ? delta : -delta);
      callbacks.onSeek?.(timelineSnap(time, data.duration, data.fps));
    });
    const row = make('div', 'atl-row atl-track-row'), lane = make('div', 'atl-lane atl-shared-lane');
    const activeMovement = movementFor(data.activeMovementId);
    lane.style.setProperty('--movement-color', activeMovement ? timelineColor(activeMovement.color) : '#75766f');
    lane.tabIndex = enabled() ? 0 : -1;
    lane.setAttribute('aria-label', 'Ortak zaman çubuğu: sürükleyerek aralık seçin');
    const selection = data.selection;
    const intervals = data.records.filter(record => !selection?.id || record.id !== selection.id);
    const packed = timelinePack([...intervals, ...(selection ? [{ ...selection, __draft: true }] : [])]);
    // Overlaps share this track; compact levels keep every saved record reachable.
    // The empty strip below the records remains available for drawing a new range.
    lane.style.height = `${Math.max(64, 38 + (Math.max(0, ...packed.map(item => item.level)) + 1) * 26)}px`;
    for (const { record, level } of packed) {
      const recordMovement = movementFor(record.movement_id);
      if (record.__draft) { lane.append(draftBar(selection, recordMovement, level)); continue; }
      const name = recordMovement?.name || record.label || 'Hareket';
      const bar = make('button', 'atl-record', `${name} · ${labelRange(record)}`); bar.type = 'button'; bar.disabled = !enabled();
      bar.dataset.record = record.id; bar.dataset.movement = record.movement_id || '';
      bar.style.setProperty('--movement-color', timelineColor(recordMovement?.color || record.movement_color));
      bar.style.top = `${8 + level * 26}px`; place(bar, record);
      bar.title = `${name} · ${labelRange(record)}`;
      bar.setAttribute('aria-label', `${name}, ${labelRange(record)}: aralığı düzenle`);
      bar.addEventListener('click', event => { event.stopPropagation(); void callback('onSelect', record); });
      lane.append(bar);
    }
    lane.addEventListener('keydown', event => {
      if (!enabled() || event.target !== lane) return;
      if (event.code === 'Space' || event.key === 'Enter') {
        event.preventDefault();
        const interval = timelineInterval(data.currentTime, data.currentTime + minimum(), data.duration, data.fps);
        if (interval) void callback('onDraft', { ...interval, movement_id: data.activeMovementId || null, id: null });
      }
    });
    addPlayhead(lane); row.append(lane); canvas.append(row);
    zoomLabel.value = `${zoom}×`; minus.disabled = !enabled() || zoom <= 1; plus.disabled = !enabled() || zoom >= 16; fit.disabled = !enabled() || zoom === 1;
    root.setAttribute('aria-disabled', String(!enabled())); updateClock(data.currentTime); status.textContent = describe(); scroll.scrollLeft = previousScroll;
    if (focusedHandle) {
      const replacement = [...canvas.querySelectorAll('.atl-handle')].find(handle =>
        handle.dataset.edge === focusedHandle.edge);
      if (replacement && !replacement.disabled) replacement.focus({ preventScroll: true });
    }
  }
  function timeAt(event, surface) {
    const rect = surface.getBoundingClientRect();
    return timelinePoint(event.clientX, rect.left, rect.width, data.duration);
  }
  function finishInteraction(cancelled) {
    const current = interaction;
    if (!current) return;
    interaction = null;
    try { current.target.releasePointerCapture(current.pointerId); } catch { /* Capture may already be released by the browser. */ }
    if (cancelled) { render(); return; }
    if (current.kind === 'new' && Math.abs(current.lastX - current.originX) < 3) {
      render(); callbacks.onSeek?.(timelineSnap(current.anchor, data.duration, data.fps)); return;
    }
    const selection = { ...current.base, ...current.range, movement_id: current.movementId };
    if (current.kind === 'new') selection.id = null;
    void callback('onDraft', selection);
  }
  function cancelInteraction() { finishInteraction(true); }
  listen(root, 'pointerdown', event => {
    if (!enabled() || event.button !== 0 || interaction || event.target.closest('.atl-record')) return;
    const surface = event.target.closest('.atl-lane');
    if (!surface) return;
    const handle = event.target.closest('.atl-handle'), base = handle ? data.selection : null;
    if (handle && !base) return;
    event.preventDefault();
    const anchor = timeAt(event, surface), target = handle || surface;
    let preview;
    if (handle) preview = handle.closest('.atl-selection');
    else { preview = make('div', 'atl-selection atl-drag-preview'); preview.append(make('span', 'atl-range-text')); surface.append(preview); }
    interaction = { pointerId: event.pointerId, kind: handle ? 'resize' : 'new', edge: handle?.dataset.edge, target, surface, preview,
      movementId: (handle ? base.movement_id : data.activeMovementId) || null, originX: event.clientX, lastX: event.clientX, anchor, base: base ? { ...base } : {},
      range: handle ? { start_sec: base.start_sec, end_sec: base.end_sec } : timelineInterval(anchor, anchor, data.duration, data.fps) };
    root.classList.add('atl-dragging');
    try { target.setPointerCapture(event.pointerId); } catch { cancelInteraction(); return; }
    place(preview, interaction.range);
  });
  listen(root, 'pointermove', event => {
    const current = interaction;
    if (!current || event.pointerId !== current.pointerId) return;
    event.preventDefault(); current.lastX = event.clientX;
    const time = timeAt(event, current.surface);
    current.range = current.kind === 'resize'
      ? timelineResize(current.base, current.edge, time, data.duration, data.fps)
      : timelineInterval(current.anchor, time, data.duration, data.fps);
    if (!current.range) return;
    place(current.preview, current.range);
    current.preview.querySelector('.atl-range-text').textContent = labelRange(current.range);
    status.textContent = `Seçim: ${labelRange(current.range)}`;
  });
  listen(root, 'pointerup', event => { if (interaction?.pointerId === event.pointerId) { root.classList.remove('atl-dragging'); finishInteraction(false); } });
  listen(root, 'pointercancel', event => { if (interaction?.pointerId === event.pointerId) { root.classList.remove('atl-dragging'); cancelInteraction(); } });
  listen(root, 'lostpointercapture', event => { if (interaction?.pointerId === event.pointerId) { root.classList.remove('atl-dragging'); cancelInteraction(); } });
  function zoomTo(next) {
    if (!enabled() || interaction) return;
    const focusTime = data.selection ? (data.selection.start_sec + data.selection.end_sec) / 2 : data.currentTime;
    zoom = Math.max(1, Math.min(16, next)); render();
    scroll.scrollLeft = Math.max(0, percent(focusTime) / 100 * trackWidth - scroll.clientWidth / 2);
  }
  listen(minus, 'click', () => zoomTo(zoom / 2)); listen(plus, 'click', () => zoomTo(zoom * 2)); listen(fit, 'click', () => { zoomTo(1); scroll.scrollLeft = 0; });
  const observer = typeof ResizeObserver === 'function' ? new ResizeObserver(() => { if (!interaction) render(); }) : null;
  observer?.observe(scroll);
  render();
  return {
    setData(next) {
      const oldDuration = data.duration;
      data = { ...data, ...next, duration: timelineDuration(next.duration ?? data.duration) };
      if (interaction && (data.disabled || data.duration !== oldDuration)) cancelInteraction();
      if (!interaction) render(); else updateClock(data.currentTime);
    },
    setCurrentTime: updateClock,
    cancelInteraction() { root.classList.remove('atl-dragging'); cancelInteraction(); },
    destroy() { destroyed = true; cancelInteraction(); observer?.disconnect(); for (const clean of eventCleanups) clean(); root.replaceChildren(); },
  };
}
