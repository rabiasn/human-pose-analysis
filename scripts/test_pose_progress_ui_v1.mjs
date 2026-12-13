// UI progress semantics only: no browser, model inference or video outputs.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const source = await readFile(new URL('../app/pose_comparison_v1/app.js', import.meta.url), 'utf8');
const start = source.indexOf('// Pure presentation model:');
const end = source.indexOf('// DOM rendering stays separate', start);
assert.ok(start >= 0 && end > start, 'The pure progress model must remain separately testable.');
const moduleUrl = 'data:text/javascript;base64,' + Buffer.from(source.slice(start, end)).toString('base64');
const { describeAnalysisProgress: describe } = await import(moduleUrl);

function job(overrides = {}) {
  return {
    id: 'run-a', video_id: 'video-a', name: 'sample-a.mp4',
    frame_step: 50, status: 'running', libraries: ['mediapipe', 'openpose', 'mmpose'],
    progress: { stage: 'inference', library: 'mmpose', completed: 9, total: 110 },
    ...overrides,
  };
}

test('no relevant job leaves the analysis card empty', () => {
  assert.equal(describe([], null), null);
  assert.equal(describe([job({ status: 'completed' })], 'another-video'), null);
});

test('running library reports its own sample count, not overall or accuracy percent', () => {
  const info = describe([job()], 'video-a');
  assert.equal(info.title, 'Analiz sürüyor');
  assert.equal(info.counter, '9 / 110 örnek kare');
  assert.ok(Math.abs(info.fraction - 100 * 9 / 110) < 1e-10);
  assert.match(info.detail, /MMPose/);
  assert.match(info.detail, /her 50 karede bir/);
  assert.match(info.note, /yalnızca bu aşamanın ilerlemesidir/);
  assert.doesNotMatch(info.note, /doğruluk|başarı oranı|tahmini süre/i);
});

test('earlier libraries are neutral past stages, never successful detections', () => {
  const steps = describe([job()], 'video-a').steps;
  assert.deepEqual(steps.map(({ label, state }) => [label, state]), [
    ['Hazırlık', 'past'], ['MediaPipe', 'past'], ['OpenPose', 'past'],
    ['MMPose', 'current'], ['Video kaydı', 'upcoming'],
  ]);
  for (const step of steps) {
    assert.ok(['past', 'current', 'upcoming'].includes(step.state));
    assert.doesNotMatch(step.label, /✓|başarılı|tamamlandı/i);
  }
});

test('only selected libraries appear in the stage list', () => {
  const info = describe([job()], 'video-a');
  assert.equal(info.steps.length, 5);
  assert.ok(!info.steps.some(step => step.label === 'DeeperCut'));
  const single = describe([job({ libraries: ['mmpose'] })], 'video-a');
  assert.deepEqual(single.steps.map(step => step.label), ['Hazırlık', 'MMPose', 'Video kaydı']);
});

test('first model frame can remain at zero without inventing progress', () => {
  const info = describe([job({ progress: { stage: 'inference', library: 'mmpose', completed: 0, total: 110 } })], 'video-a');
  assert.equal(info.fraction, 0);
  assert.equal(info.counter, '0 / 110 örnek kare');
  assert.match(info.note, /Model yüklenirken ilk kare bir süre bekleyebilir/);
});

test('new sample count changes the update identity', () => {
  const first = describe([job()], 'video-a');
  const next = describe([job({ progress: { stage: 'inference', library: 'mmpose', completed: 10, total: 110 } })], 'video-a');
  assert.notEqual(first.key, next.key);
  assert.ok(next.fraction > first.fraction);
});

test('model file preparation has no invented percentage', () => {
  const info = describe([job({ progress: { stage: 'provenance', completed: 0, total: 0 } })], 'video-a');
  assert.equal(info.fraction, null);
  assert.equal(info.counter, 'Hazırlanıyor');
  assert.match(info.detail, /Model dosyaları kontrol ediliyor/);
  assert.deepEqual(info.steps.filter(step => step.state === 'current').map(step => step.label), ['Hazırlık']);
});

test('sampling and drawing use counts for their own stage', () => {
  for (const stage of ['sampling', 'rendering']) {
    const info = describe([job({ progress: { stage, completed: 20, total: 80 } })], 'video-a');
    assert.equal(info.fraction, 25);
    assert.equal(info.counter, '20 / 80 örnek kare');
    assert.match(info.note, /yalnızca bu aşamanın/);
  }
});

test('encoding remains indeterminate until job completion', () => {
  for (const completed of [0, 1]) {
    const info = describe([job({ progress: { stage: 'encoding', completed, total: 1 } })], 'video-a');
    assert.equal(info.fraction, null);
    assert.match(info.detail, /videosu kaydediliyor/);
    assert.equal(info.steps.at(-1).state, 'current');
  }
});

test('running job takes priority over selected history and queued jobs', () => {
  const history = job({ id: 'old', video_id: 'history', status: 'completed' });
  const queue = job({ id: 'queue', status: 'queued' });
  const active = job({ id: 'active' });
  const info = describe([history, queue, active], 'history');
  assert.equal(info.job.id, 'active');
  assert.equal(info.queue, '1 video sırada: sample-a.mp4');
});

test('queue ordering and count reflect queued jobs only', () => {
  const first = job({ id: 'q1', name: 'first.mp4', status: 'queued' });
  const second = job({ id: 'q2', name: 'second.mp4', status: 'queued' });
  const info = describe([job({ status: 'completed' }), first, second], 'video-a');
  assert.equal(info.job.id, 'q1');
  assert.equal(info.title, 'İşlem sırada');
  assert.equal(info.counter, 'Bekliyor');
  assert.equal(info.fraction, null);
  assert.equal(info.queue, '2 video sırada: first.mp4, second.mp4');
});

test('completed focus points to its latest result rather than unrelated history', () => {
  const old = job({ id: 'old', status: 'completed', result_path: '/old-result.json' });
  const latest = job({ id: 'new', status: 'completed', result_path: '/new-result.json' });
  const other = job({ id: 'other', video_id: 'other', status: 'completed' });
  const info = describe([old, latest, other], 'video-a');
  assert.equal(info.job, latest);
  assert.equal(info.job.result_path, '/new-result.json');
  assert.equal(info.fraction, 100);
  assert.equal(info.title, 'Analiz tamamlandı');
  assert.match(info.note, /Yeni sonuç hazır/);
});

test('failed or incomplete jobs never present fake completion percentage', () => {
  const titles = { partial: 'Analiz eksik tamamlandı', cancelled: 'Analiz durduruldu',
    error: 'Analiz tamamlanamadı', interrupted: 'İşlem yarıda kaldı' };
  for (const [status, title] of Object.entries(titles)) {
    const info = describe([job({ status, progress: { stage: 'complete', completed: 110, total: 110 } })], 'video-a');
    assert.equal(info.running, false);
    assert.equal(info.title, title);
    assert.equal(info.fraction, null);
    assert.equal(info.counter, 'Ayrıntıyı inceleyin');
    assert.ok(info.steps.every(step => step.state !== 'current'));
  }
});

test('out-of-range counters are clamped to stage bounds', () => {
  for (const [completed, expected] of [[-5, 0], [999, 110]]) {
    const info = describe([job({ progress: { stage: 'inference', library: 'mmpose', completed, total: 110 } })], 'video-a');
    assert.equal(info.fraction, 100 * expected / 110);
    assert.equal(info.counter, `${expected} / 110 örnek kare`);
  }
});

test('invalid stage totals remain indeterminate', () => {
  for (const total of [0, -1, NaN, Infinity, '110', null, undefined]) {
    const info = describe([job({ progress: { stage: 'inference', library: 'mmpose', completed: 9, total } })], 'video-a');
    assert.equal(info.fraction, null);
    assert.equal(info.counter, 'Hazırlanıyor');
  }
});

test('missing progress remains a preparation state', () => {
  for (const progress of [null, undefined, {}]) {
    const info = describe([job({ progress })], 'video-a');
    assert.equal(info.fraction, null);
    assert.equal(info.counter, 'Hazırlanıyor');
  }
});

test('successful completion can be shown without inventing a sample count', () => {
  const info = describe([job({ status: 'completed', progress: {} })], 'video-a');
  assert.equal(info.fraction, 100);
  assert.equal(info.counter, 'Sonuç hazır');
});

test('failure note is a bounded first-line diagnostic', () => {
  const info = describe([job({ status: 'error', error: 'x'.repeat(300) + '\nprivate detail' })], 'video-a');
  assert.equal(info.note.length, 240);
  assert.ok(!info.note.includes('\n'));
  assert.ok(!info.note.includes('private detail'));
});
