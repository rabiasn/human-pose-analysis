import { createAnnotationTimeline } from '/annotation_timeline_v1.js';

// Human interval labels stay separate from pose predictions and model settings.
export function annotationTime(value) {
  if (!Number.isFinite(value)) return '—';
  const ms = Math.max(0, Math.round(value * 1000)), seconds = Math.floor(ms / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2, '0')}:${String(seconds % 60).padStart(2, '0')}.${String(ms % 1000).padStart(3, '0')}`;
}
export function intervalPayload(values, duration) {
  const start = values.start_sec === '' ? NaN : Number(values.start_sec);
  const end = values.end_sec === '' ? NaN : Number(values.end_sec);
  const label = String(values.label ?? '').trim(), notes = String(values.notes ?? '').trim();
  if (!Number.isFinite(start) || !Number.isFinite(end) || !(0 <= start && start < end && end <= duration))
    throw new Error('Başlangıç ve bitişi kontrol edin: 0 ≤ başlangıç < bitiş ≤ video süresi olmalı.');
  if (!label || label.length > 120) throw new Error('Bir hareket seçin (hareket adı en fazla 120 karakter).');
  if (notes.length > 1000) throw new Error('Not en fazla 1000 karakter olabilir.');
  return { start_sec: start, end_sec: end, label, notes };
}

export function createAnnotationController({ api, toast, onModeChange }) {
  const $ = id => document.getElementById(id);
  const dom = {
    layout: document.querySelector('.workspace-layout'), comparison: $('comparison-workspace'),
    workspace: $('annotation-workspace'), settings: document.querySelector('.settings-sidebar'),
    compareTab: $('comparison-workflow-tab'), annotationTab: $('annotation-workflow-tab'),
    select: $('annotation-video-select'), player: $('annotation-video'), empty: $('annotation-empty-video'),
    detail: $('annotation-video-detail'), clock: $('annotation-current-time'), mediaError: $('annotation-video-error'),
    form: $('annotation-form'), fields: $('annotation-fields'), start: $('annotation-start'), end: $('annotation-end'),
    startView: $('annotation-start-view'), endView: $('annotation-end-view'), label: $('annotation-label'), notes: $('annotation-notes'),
    selectedMovement: $('annotation-selected-movement'), selectionHint: $('annotation-selection-hint'),
    save: $('annotation-save'), reset: $('annotation-reset'), status: $('annotation-form-status'), formTitle: $('annotation-form-title'), storage: $('annotation-storage-status'),
    rows: $('annotation-table-body'), count: $('annotation-count'), export: $('annotation-export'),
    takeStart: $('annotation-take-start'), takeEnd: $('annotation-take-end'), movementList: $('annotation-movement-list'),
    addMovement: $('annotation-add-movement'), movementForm: $('annotation-movement-form'), movementName: $('annotation-movement-name'),
    movementColor: $('annotation-movement-color'), movementSave: $('annotation-movement-save'), movementCancel: $('annotation-movement-cancel'),
    confirmDialog: $('annotation-confirm-dialog'), confirmText: $('annotation-confirm-message'),
    confirmCancel: $('annotation-confirm-cancel'), confirmAccept: $('annotation-confirm-accept'),
  };
  let active = false, videos = [], preferred = null, videoId = null, video = null, records = [], movements = [];
  let activeMovementId = null, editing = null, movementEditing = null, busy = false, loading = false, csvState = null;
  let requestVersion = 0, catalogVersion = 0, baseline = '', listSignature = '', pendingConfirmation = null;
  const movement = () => movements.find(item => item.id === activeMovementId);
  const color = value => /^#[0-9a-f]{6}$/i.test(value || '') ? value : '#4776a2';
  const values = () => ({ start_sec: dom.start.value, end_sec: dom.end.value, label: movement()?.name || '', notes: dom.notes.value });
  const snapshot = () => JSON.stringify({ ...values(), label: '', movement_id: dom.start.value || dom.end.value || dom.notes.value ? activeMovementId : null });
  const dirty = () => snapshot() !== baseline;
  const movementDirty = () => movementEditing && (dom.movementName.value !== movementEditing.name || dom.movementColor.value.toLowerCase() !== movementEditing.color.toLowerCase());
  const message = (text, error = false) => { dom.status.textContent = text; dom.status.classList.toggle('is-error', error); };
  function showStorage(info) {
    csvState = info || null;
    const states = {up_to_date:'CSV, kaydedilen anotasyonlarla güncel.',pending:'CSV güncellemesi bekliyor.',error:'Veritabanı kayıtları korunuyor; CSV güncellenemedi.',not_created:'CSV bir sonraki anotasyon kaydında oluşturulur.'};
    dom.storage.textContent = `Kayıt yeri: yerel veritabanı. ${video ? states[info?.state] || 'CSV durumu için sunucuyu yeniden başlatın.' : 'CSV durumu video seçildiğinde gösterilir.'}`;
    dom.storage.title = info?.path || ''; dom.storage.classList.toggle('is-error', info?.state === 'error');
  }
  function savedMessage(text) {
    if (csvState?.state === 'up_to_date') return `${text} CSV otomatik güncellendi.`;
    if (csvState?.state === 'error' || csvState?.state === 'pending') return `${text} CSV güncellenemedi; veritabanı kaydı korunuyor.`;
    return text;
  }
  const validRange = () => video && dom.start.value !== '' && dom.end.value !== '' && Number.isFinite(Number(dom.start.value)) && Number.isFinite(Number(dom.end.value)) && 0 <= Number(dom.start.value) && Number(dom.start.value) < Number(dom.end.value) && Number(dom.end.value) <= video.duration_sec;

  function finishConfirmation(accepted) {
    const resolve = pendingConfirmation; pendingConfirmation = null;
    if (dom.confirmDialog.open) dom.confirmDialog.close();
    resolve?.(accepted);
  }
  function askConfirmation(text, acceptText = 'Onayla') {
    if (pendingConfirmation || busy) return Promise.resolve(false);
    dom.confirmText.textContent = text; dom.confirmAccept.textContent = acceptText;
    return new Promise(resolve => {
      pendingConfirmation = resolve;
      try { dom.confirmDialog.showModal(); dom.confirmCancel.focus(); }
      catch { pendingConfirmation = null; resolve(false); }
    });
  }
  dom.confirmCancel.addEventListener('click', () => finishConfirmation(false));
  dom.confirmAccept.addEventListener('click', () => finishConfirmation(true));
  dom.confirmDialog.addEventListener('cancel', event => { event.preventDefault(); finishConfirmation(false); });
  dom.confirmDialog.addEventListener('close', () => { if (!dom.confirmDialog.open && pendingConfirmation) finishConfirmation(false); });
  async function confirmDiscard() {
    if (busy) { toast('Kayıt işlemi tamamlanana kadar bekleyin.'); return false; }
    if (pendingConfirmation) return false;
    return !(dirty() || movementDirty()) || await askConfirmation('Kaydedilmemiş değişiklikler var. Değişiklikler bırakılsın mı?', 'Değişiklikleri bırak');
  }
  function controls() {
    dom.fields.disabled = !video || loading || busy || Boolean(movementEditing);
    dom.select.disabled = busy; dom.addMovement.disabled = busy || loading;
    dom.export.classList.toggle('disabled', !video || loading || busy);
    dom.export.setAttribute('aria-disabled', String(!video || loading || busy));
    for (const root of [dom.rows, dom.movementList, dom.movementForm]) root.querySelectorAll('button,input').forEach(item => { item.disabled = loading || busy; });
    dom.save.disabled = !validRange() || !movement() || busy || loading || Boolean(movementEditing);
    dom.save.textContent = busy ? 'Kaydediliyor…' : editing ? 'Aralığı güncelle' : 'Aralığı kaydet';
  }
  function updateSelectionUI() {
    dom.startView.textContent = dom.start.value === '' ? '—' : annotationTime(Number(dom.start.value));
    dom.endView.textContent = dom.end.value === '' ? '—' : annotationTime(Number(dom.end.value));
    dom.selectedMovement.textContent = movement()?.name || 'Hareket seçin'; dom.label.value = movement()?.name || '';
    dom.formTitle.textContent = editing ? 'Aralığı düzenle' : 'Yeni hareket aralığı';
    dom.selectionHint.textContent = validRange() ? (!movement() ? 'Aralık seçildi. Hareket listesinden bir hareket seçip kaydedin.' : dirty() ? 'Seçim henüz kaydedilmedi. Sınırları veya hareketi değiştirip kaydedebilirsiniz.' : editing ? 'Kayıtlı aralık seçili. Sınırlarını veya hareketini değiştirebilirsiniz.' : 'Aralığı kaydedebilirsiniz.') : 'Ortak zaman barında sürükleyerek aralık seçin, ardından hareketi belirleyin.';
    controls();
  }
  function closeMovementEditor() { movementEditing = null; dom.movementForm.hidden = true; }
  function clearDraft() {
    dom.form.reset(); dom.start.value = ''; dom.end.value = ''; editing = null; baseline = snapshot(); message('');
    updateSelectionUI(); renderTimeline();
  }
  function acceptMovements(items) {
    movements = Array.isArray(items) ? items : [];
    if (!movements.some(item => item.id === activeMovementId)) activeMovementId = null;
  }
  function seek(record) {
    if (!video) return;
    dom.player.currentTime = Math.max(0, Math.min(record.start_sec, video.duration_sec)); dom.player.pause();
    dom.clock.textContent = annotationTime(dom.player.currentTime); timeline.setCurrentTime(dom.player.currentTime);
  }
  async function selectRecord(record) {
    if (busy || loading || !await confirmDiscard()) { renderTimeline(); return false; }
    closeMovementEditor(); editing = record; activeMovementId = record.movement_id || movements.find(item => item.name === record.label)?.id || null;
    dom.start.value = String(record.start_sec); dom.end.value = String(record.end_sec); dom.notes.value = record.notes || '';
    baseline = snapshot(); message(''); renderMovementList(); updateSelectionUI(); renderTimeline(); seek(record); return true;
  }
  const timeline = createAnnotationTimeline($('annotation-timeline'), {
    onDraft: async selection => {
      if (!video || busy || loading) { renderTimeline(); return; }
      if (editing && !selection.id) {
        if (!await confirmDiscard()) { renderTimeline(); return; }
        editing = null; dom.notes.value = ''; baseline = snapshot();
      }
      activeMovementId = selection.movement_id ?? activeMovementId; dom.start.value = String(selection.start_sec); dom.end.value = String(selection.end_sec);
      message(''); renderMovementList(); updateSelectionUI(); renderTimeline();
    },
    onSelect: selectRecord,
    onSeek: seconds => { if (video) seek({ start_sec: seconds }); },
    onMovementSelect: id => selectMovement(id),
  });
  function renderTimeline() {
    timeline.setData({ duration: video?.duration_sec || 0, fps: video?.fps || 30, movements, records,
      activeMovementId, selection: validRange() ? { id: editing?.id || null, movement_id: activeMovementId, start_sec: Number(dom.start.value), end_sec: Number(dom.end.value) } : null,
      currentTime: dom.player.currentTime || 0, disabled: !video || loading || busy || Boolean(movementEditing) });
  }
  async function selectMovement(id) {
    if (id === activeMovementId) return true;
    if (busy || loading || pendingConfirmation || !movements.some(item => item.id === id)) return false;
    if (movementDirty() && !await askConfirmation('Hareket adındaki ve rengindeki değişiklikler bırakılsın mı?', 'Değişiklikleri bırak')) return false;
    activeMovementId = id; closeMovementEditor(); message('');
    renderMovementList(); updateSelectionUI(); renderTimeline(); return true;
  }
  async function editMovement(item) {
    if (!await confirmDiscard()) return;
    activeMovementId = item.id; clearDraft(); movementEditing = { ...item };
    dom.movementName.value = item.name; dom.movementColor.value = color(item.color); dom.movementForm.hidden = false;
    renderMovementList(); controls(); renderTimeline(); dom.movementName.focus();
  }
  function renderMovementList() {
    dom.movementList.replaceChildren();
    if (!movements.length) { const text = document.createElement('p'); text.className = 'annotation-hint'; text.textContent = 'Hareketler video açıldığında yüklenir.'; dom.movementList.append(text); }
    for (const item of movements) {
      const row = document.createElement('div'); row.className = 'annotation-movement-item'; row.setAttribute('role', 'listitem');
      const select = document.createElement('button'); select.type = 'button'; select.className = 'annotation-movement-select'; select.setAttribute('aria-pressed', String(item.id === activeMovementId)); select.setAttribute('aria-label', `${item.name} hareketini seç`);
      const swatch = document.createElement('i'); swatch.className = 'annotation-movement-swatch'; swatch.style.setProperty('--movement-color', color(item.color)); swatch.setAttribute('aria-hidden', 'true');
      const name = document.createElement('span'); name.className = 'movement-name'; name.textContent = item.name;
      const count = document.createElement('small'); count.textContent = `${records.filter(record => record.movement_id === item.id).length} aralık`;
      select.append(swatch, name, count); select.addEventListener('click', () => { void selectMovement(item.id); });
      const edit = document.createElement('button'); edit.type = 'button'; edit.className = 'annotation-movement-edit'; edit.textContent = 'Düzenle'; edit.setAttribute('aria-label', `${item.name}: adını ve rengini düzenle`); edit.addEventListener('click', () => { void editMovement(item); });
      row.append(select, edit); dom.movementList.append(row);
    }
    controls();
  }
  function renderRecords() {
    dom.rows.replaceChildren(); dom.count.textContent = `${records.length} kayıt`;
    if (!records.length) {
      const row = document.createElement('tr'), cell = document.createElement('td'); cell.colSpan = 4; cell.className = 'table-empty'; cell.textContent = video ? 'Bu video için henüz aralık kaydedilmedi.' : 'Henüz video seçilmedi.'; row.append(cell); dom.rows.append(row);
    }
    for (const record of records) {
      const row = document.createElement('tr'), range = document.createElement('td'), label = document.createElement('td'), notes = document.createElement('td'), actions = document.createElement('td');
      const jump = document.createElement('button'); jump.type = 'button'; jump.className = 'annotation-range'; jump.textContent = `${annotationTime(record.start_sec)} – ${annotationTime(record.end_sec)}`; jump.setAttribute('aria-label', `${jump.textContent}: videoda bu aralığa git`); jump.addEventListener('click', () => seek(record)); range.append(jump);
      const badge = document.createElement('span'); badge.className = 'annotation-label-cell'; const swatch = document.createElement('i'); swatch.className = 'annotation-movement-swatch'; swatch.style.setProperty('--movement-color', color(record.movement_color)); swatch.setAttribute('aria-hidden', 'true'); const text = document.createElement('span'); text.textContent = record.label; badge.append(swatch, text); label.append(badge); notes.textContent = record.notes || '—';
      const edit = document.createElement('button'); edit.type = 'button'; edit.className = 'quiet-button'; edit.textContent = 'Düzenle'; edit.addEventListener('click', () => { void selectRecord(record); });
      const remove = document.createElement('button'); remove.type = 'button'; remove.className = 'quiet-button annotation-delete'; remove.textContent = 'Sil';
      remove.addEventListener('click', async () => {
        if (busy || loading || !await confirmDiscard() || !await askConfirmation(`“${record.label}” aralığı listeden kaldırılsın mı?`, 'Aralığı sil')) return;
        busy = true; controls(); renderTimeline(); const id = videoId, version = requestVersion;
        try { const response = await api('/api/annotations/delete', { video_id: id, id: record.id, revision: record.revision }); if (id !== videoId || version !== requestVersion) return; records = records.filter(item => item.id !== record.id); showStorage(response.csv); clearDraft(); renderRecords(); renderMovementList(); message(savedMessage('Aralık veritabanında silindi.')); }
        catch (error) { message(error.message, true); if (error.status === 409) await refreshRecords(); }
        finally { busy = false; controls(); renderTimeline(); }
      });
      actions.className = 'annotation-row-actions'; actions.append(edit, remove); row.append(range, label, notes, actions); dom.rows.append(row);
    }
    controls();
  }
  async function refreshRecords() {
    const id = videoId, version = requestVersion;
    try { const data = await api(`/api/annotations?video_id=${encodeURIComponent(id)}`); if (id === videoId && version === requestVersion) { records = data.annotations; acceptMovements(data.movements); showStorage(data.csv); renderRecords(); renderMovementList(); updateSelectionUI(); renderTimeline(); } }
    catch (error) { message(`Liste yenilenemedi: ${error.message}`, true); }
  }
  async function loadCatalog() {
    const version = ++catalogVersion;
    try { const data = await api('/api/annotation-movements'); if (version !== catalogVersion) return; acceptMovements(data.movements); renderMovementList(); updateSelectionUI(); renderTimeline(); }
    catch (error) { message(error.status === 404 ? 'Hareket çizelgesini kullanmak için yerel sunucuyu kapatıp yeniden başlatın.' : error.message, true); }
  }
  async function selectVideo(id, { discardConfirmed = false } = {}) {
    if (id === videoId && video) return true;
    if (!discardConfirmed && !await confirmDiscard()) { dom.select.value = videoId || ''; return false; }
    const version = ++requestVersion; ++catalogVersion;
    videoId = id || null; video = null; records = []; loading = Boolean(id); closeMovementEditor(); showStorage(null);
    dom.select.value = id || ''; dom.player.pause(); dom.player.removeAttribute('src'); dom.player.load();
    dom.empty.hidden = false; dom.empty.textContent = id ? 'Video yükleniyor…' : 'Bir video seçerek başlayın.'; dom.mediaError.hidden = true;
    dom.clock.textContent = '00:00.000'; dom.detail.textContent = 'Soldaki listeden video ekleyebilir veya bir klasör tarayabilirsiniz.'; dom.export.removeAttribute('href'); clearDraft(); renderRecords(); renderMovementList();
    if (!id) { loading = false; controls(); renderTimeline(); return true; }
    try {
      const data = await api(`/api/annotations?video_id=${encodeURIComponent(id)}`);
      if (version !== requestVersion || id !== videoId) return false;
      video = data.video; records = data.annotations; acceptMovements(data.movements); loading = false; showStorage(data.csv);
      dom.detail.textContent = `${video.name} · ${annotationTime(video.duration_sec)} · ${Number(video.fps).toLocaleString('tr-TR', { maximumFractionDigits: 2 })} FPS`;
      dom.player.src = video.media_url; dom.player.load(); dom.empty.hidden = true; dom.export.href = `/api/annotations/export?video_id=${encodeURIComponent(id)}`;
      clearDraft(); renderRecords(); renderMovementList(); onModeChange?.(); return true;
    } catch (error) { if (version !== requestVersion) return false; loading = false; dom.empty.textContent = 'Video açılamadı.'; message(error.message, true); controls(); renderTimeline(); return false; }
  }
  function syncVideos(items, focus) {
    videos = items; preferred = focus; const signature = JSON.stringify(items.map(item => [item.video_id, item.name]));
    if (signature !== listSignature) {
      listSignature = signature; dom.select.replaceChildren(); const placeholder = document.createElement('option'); placeholder.value = ''; placeholder.textContent = items.length ? 'Video seçin' : 'Önce video ekleyin'; dom.select.append(placeholder);
      for (const item of items) { const option = document.createElement('option'); option.value = item.video_id; option.textContent = item.name; dom.select.append(option); } dom.select.value = videoId || '';
    }
    if (active && !loading && !busy && (!videoId || !items.some(item => item.video_id === videoId))) { const next = items.some(item => item.video_id === preferred) ? preferred : items[0]?.video_id; if (next) void selectVideo(next); }
  }
  async function setMode(next) {
    if (active === next) return true; if (!await confirmDiscard()) return false;
    if (!next) { dom.player.pause(); closeMovementEditor(); clearDraft(); }
    active = next; dom.comparison.hidden = next; dom.workspace.hidden = !next; dom.settings.hidden = next; dom.layout.classList.toggle('annotation-mode', next);
    document.querySelector('.queue-heading > span:first-child').textContent = next ? 'Video listesi' : 'Dosya kuyruğu';
    dom.compareTab.classList.toggle('active', !next); dom.annotationTab.classList.toggle('active', next);
    for (const [button, selected] of [[dom.compareTab, !next], [dom.annotationTab, next]]) { button.setAttribute('aria-selected', String(selected)); button.tabIndex = selected ? 0 : -1; }
    document.querySelector('.skip-link').href = next ? '#annotation-workspace' : '#comparison-workspace'; onModeChange?.();
    if (next) { syncVideos(videos, preferred); if (!movements.length && !loading) void loadCatalog(); }
    return true;
  }
  dom.compareTab.addEventListener('click', () => { void setMode(false); }); dom.annotationTab.addEventListener('click', () => { void setMode(true); });
  for (const button of [dom.compareTab, dom.annotationTab]) button.addEventListener('keydown', async event => { if (!['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(event.key)) return; event.preventDefault(); event.stopPropagation(); const next = event.key === 'End' || (event.key !== 'Home' && button === dom.compareTab); if (await setMode(next)) (next ? dom.annotationTab : dom.compareTab).focus(); });
  dom.select.addEventListener('change', () => { void selectVideo(dom.select.value); });
  dom.form.addEventListener('submit', async event => {
    event.preventDefault(); if (!video || busy || loading) return;
    let payload; try { payload = intervalPayload(values(), video.duration_sec); if (!movement()) throw new Error('Bir hareket seçin.'); } catch (error) { message(error.message, true); return; }
    busy = true; controls(); renderTimeline(); message('Kaydediliyor…'); const id = videoId, version = requestVersion;
    try {
      const response = await api(editing ? '/api/annotations/update' : '/api/annotations', { ...payload, movement_id: activeMovementId, video_id: id, ...(editing ? { id: editing.id, revision: editing.revision } : {}) });
      if (version !== requestVersion || id !== videoId) return;
      records = records.filter(record => record.id !== response.annotation.id); records.push(response.annotation); records.sort((a, b) => a.start_sec - b.start_sec || a.end_sec - b.end_sec);
      showStorage(response.csv); clearDraft(); renderRecords(); renderMovementList(); message(savedMessage('Aralık veritabanına kaydedildi.')); toast(csvState?.state === 'error' || csvState?.state === 'pending' ? 'Anotasyon kaydedildi; CSV güncellenemedi.' : 'Anotasyon kaydedildi.');
    } catch (error) { message(error.message, true); if (error.status === 409) await refreshRecords(); }
    finally { busy = false; controls(); renderTimeline(); }
  });
  dom.addMovement.addEventListener('click', async () => {
    if (busy || loading || pendingConfirmation) return;
    if (movementDirty() && !await askConfirmation('Hareket adındaki ve rengindeki değişiklikler bırakılsın mı?', 'Değişiklikleri bırak')) return;
    busy = true; controls(); renderTimeline(); ++catalogVersion;
    try { const data = await api('/api/annotation-movements', {}); movements.push(data.movement); activeMovementId = data.movement.id; closeMovementEditor(); renderMovementList(); updateSelectionUI(); message(`${data.movement.name} eklendi. Adını Düzenle ile değiştirebilirsiniz.`); }
    catch (error) { message(error.message, true); }
    finally { busy = false; controls(); renderTimeline(); }
  });
  dom.movementForm.addEventListener('submit', async event => {
    event.preventDefault(); if (!movementEditing || busy) return;
    busy = true; controls(); renderTimeline(); ++catalogVersion;
    try {
      const data = await api('/api/annotation-movements/update', { id: movementEditing.id, revision: movementEditing.revision, name: dom.movementName.value, color: dom.movementColor.value });
      movements = movements.map(item => item.id === data.movement.id ? data.movement : item); closeMovementEditor(); clearDraft();
      if (video) await refreshRecords(); else renderMovementList(); message(savedMessage('Hareket adı ve rengi kaydedildi.'));
    } catch (error) { message(error.message, true); if (error.status === 409) await loadCatalog(); }
    finally { busy = false; controls(); updateSelectionUI(); renderTimeline(); }
  });
  dom.movementCancel.addEventListener('click', async () => { if (!movementDirty() || await askConfirmation('Hareket adındaki ve rengindeki değişiklikler bırakılsın mı?', 'Değişiklikleri bırak')) { closeMovementEditor(); updateSelectionUI(); renderTimeline(); } });
  dom.reset.addEventListener('click', async () => { if (await confirmDiscard()) { closeMovementEditor(); clearDraft(); } });
  function takeTime(field) { if (!video || !Number.isFinite(dom.player.currentTime)) return; field.value = String(Math.max(0, Math.min(Math.floor(dom.player.currentTime * 1000) / 1000, video.duration_sec))); message(''); updateSelectionUI(); renderTimeline(); }
  dom.takeStart.addEventListener('click', () => takeTime(dom.start)); dom.takeEnd.addEventListener('click', () => takeTime(dom.end));
  dom.player.addEventListener('timeupdate', () => { dom.clock.textContent = annotationTime(dom.player.currentTime); timeline.setCurrentTime(dom.player.currentTime); });
  dom.player.addEventListener('loadedmetadata', () => { dom.empty.hidden = true; dom.mediaError.hidden = true; timeline.setCurrentTime(dom.player.currentTime); });
  dom.player.addEventListener('error', () => { if (!video || !dom.player.getAttribute('src')) return; dom.mediaError.hidden = false; dom.mediaError.textContent = 'Tarayıcı videoyu oynatamadı. Kaynak dosyayı kontrol edin; MP4 (H.264) biçiminde deneyebilirsiniz. Etiketler değiştirilmedi.'; });
  dom.export.addEventListener('click', event => { if (!video || busy || loading) event.preventDefault(); });
  window.addEventListener('beforeunload', event => { if (busy || dirty() || movementDirty()) { event.preventDefault(); event.returnValue = ''; } });
  clearDraft(); renderMovementList();
  return { isActive: () => active, videoId: () => videoId, selectVideo, syncVideos, confirmDiscard, clearDraft };
}
