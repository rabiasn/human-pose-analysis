import test from 'node:test';
import assert from 'node:assert/strict';
import { timelineDuration, timelineFrame, timelineClamp, timelineSnap, timelinePoint, timelineInterval,
  timelineResize, timelineTicks, timelinePack, timelineColor, timelineTime } from '../app/pose_comparison_v1/annotation_timeline_v1.js';
const near=(actual,expected)=>assert.ok(Math.abs(actual-expected)<1e-9,`${actual} != ${expected}`);

test('video duration and frame step reject missing or invalid metadata',()=>{
  for(const n of [0,-1,NaN,Infinity,'30',null]) assert.equal(timelineDuration(n),0);
  assert.equal(timelineDuration(10.007),10.007);near(timelineFrame(30),1/30);assert.equal(timelineFrame(0),.1);
});
test('pointer position maps into the actual lane and stays inside source duration',()=>{
  assert.equal(timelinePoint(150,100,200,10),2.5);assert.equal(timelinePoint(50,100,200,10),0);
  assert.equal(timelinePoint(900,100,200,10),10);assert.equal(timelinePoint(150,100,0,10),0);
});
test('clamp and frame snapping never exceed the video',()=>{
  assert.equal(timelineClamp(-5,10),0);assert.equal(timelineClamp(12,10),10);near(timelineSnap(1.04,10,30),31/30);
  assert.equal(timelineSnap(100,10.006,30),10.006);assert.equal(timelineClamp(NaN,10),0);
});
test('forward and reverse drag select the same range',()=>{
  assert.deepEqual(timelineInterval(1,3,10,30),timelineInterval(3,1,10,30));
  assert.deepEqual(timelineInterval(1,3,10,30),{start_sec:1,end_sec:3});
});
test('single click geometry creates at most one minimum-frame interval',()=>{
  const range=timelineInterval(2,2,10,30);near(range.end_sec-range.start_sec,1/30);assert.equal(timelineInterval(0,1,0,30),null);
});
test('minimum range at the last frame cannot cross video end',()=>{
  const range=timelineInterval(10,10,10,30);assert.equal(range.end_sec,10);near(range.end_sec-range.start_sec,1/30);
});
test('very short videos still have a bounded selectable range',()=>{
  const range=timelineInterval(0,0,.01,30);assert.deepEqual(range,{start_sec:0,end_sec:.01});
});
test('resize start preserves end and enforces minimum one frame',()=>{
  const range=timelineResize({start_sec:1,end_sec:3},'start',5,10,30);assert.equal(range.end_sec,3);near(range.start_sec,3-1/30);
});
test('resize end preserves start and clamps requested left crossing',()=>{
  const range=timelineResize({start_sec:1,end_sec:3},'end',-2,10,30);assert.equal(range.start_sec,1);near(range.end_sec,1+1/30);
});
test('fractional source frame rates are honored',()=>{
  const fps=29.980013,range=timelineInterval(.8,2.3,10.00667,fps);
  near(range.start_sec*fps,Math.round(.8*fps));near(range.end_sec*fps,Math.round(2.3*fps));
});
test('resizing one boundary preserves the other legacy sub-frame timestamp exactly',()=>{
  const old={start_sec:1.125,end_sec:3.578};
  assert.equal(timelineResize(old,'end',5,10,30).start_sec,1.125);
  assert.equal(timelineResize(old,'start',.2,10,30).end_sec,3.578);
});
test('ruler tick list stays bounded at long duration and high zoom',()=>{
  const ticks=timelineTicks(20000,50000);assert.ok(ticks.length>0&&ticks.length<=1001);assert.equal(ticks[0],0);assert.ok(ticks.every(t=>t>=0&&t<=20000));
  assert.deepEqual(timelineTicks(0,500),[]);
});
test('overlapping intervals occupy separate rows without rewriting source records',()=>{
  const items=[{id:'b',start_sec:2,end_sec:4},{id:'a',start_sec:1,end_sec:3},{id:'c',start_sec:4,end_sec:5}];
  const original=JSON.stringify(items),packed=timelinePack(items);
  assert.deepEqual(packed.map(p=>[p.record.id,p.level]),[['a',0],['b',1],['c',0]]);assert.equal(JSON.stringify(items),original);
});
test('movement colors accept only six-digit hex values',()=>{
  assert.equal(timelineColor('#ABC123'),'#ABC123');
  for(const color of ['red','#fff','#112233;display:none','url(test)',null])assert.equal(timelineColor(color),'#4776a2');
});
test('time display carries rounded milliseconds into next minute',()=>{
  assert.equal(timelineTime(59.9999),'01:00.000');assert.equal(timelineTime(0),'00:00.000');assert.equal(timelineTime(NaN),'—');
});
