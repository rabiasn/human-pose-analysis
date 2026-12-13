// Canvas receives independent model outputs; no inference, browser, or user data writes.
import assert from 'node:assert/strict';
import test from 'node:test';
import {drawPoseModel,poseDrawingData,POSE_SCHEMAS} from '../app/pose_comparison_v1/pose_canvas_v1.js';

const libraries=['mediapipe','openpose','mmpose','deepercut'];
const counts={mediapipe:33,openpose:25,mmpose:17,deepercut:17};
const mpEdges=[[0,1],[1,2],[2,3],[3,7],[0,4],[4,5],[5,6],[6,8],[9,10],[11,12],[11,13],[13,15],[15,17],[15,19],[15,21],[17,19],[12,14],[14,16],[16,18],[16,20],[16,22],[18,20],[11,23],[12,24],[23,24],[23,25],[25,27],[27,29],[29,31],[27,31],[24,26],[26,28],[28,30],[30,32],[28,32]];
const opEdges=[[1,8],[1,2],[2,3],[3,4],[1,5],[5,6],[6,7],[8,9],[9,10],[10,11],[8,12],[12,13],[13,14],[1,0],[0,15],[15,17],[0,16],[16,18],[14,19],[19,20],[14,21],[11,22],[22,23],[11,24],[2,17],[5,18]];
const cocoEdges=[[0,1],[0,2],[1,3],[2,4],[1,2],[3,5],[4,6],[5,6],[5,7],[7,9],[6,8],[8,10],[5,11],[6,12],[11,12],[11,13],[13,15],[12,14],[14,16]];
const mpMap={11:11,12:12,13:13,14:14,15:15,16:16,23:23,24:24,25:25,26:26,27:27,28:28};
const opMap={11:5,12:2,13:6,14:3,15:7,16:4,23:12,24:9,25:13,26:10,27:14,28:11};
const cocoMap={11:5,12:6,13:7,14:8,15:9,16:10,23:11,24:12,25:13,26:14,27:15,28:16};
const commonEdges=[[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28]];
const image={naturalWidth:576,naturalHeight:1024};
function scheme(library){const map=library==='mediapipe'?mpMap:library==='openpose'?opMap:cocoMap;return {expected:counts[library],edges:structuredClone(library==='mediapipe'?mpEdges:library==='openpose'?opEdges:cocoEdges),common_map:{...map},common_ids:Object.values(map),low_score_level:library==='mediapipe'?.5:library==='deepercut'?null:.3};}
function model(library){const offset=libraries.indexOf(library)*.731;return {library,native_expected:counts[library],detection_status:'POSE_RETURNED',points:Array.from({length:counts[library]},(_,native_id)=>({native_id,x_px:55.25+native_id*3.17+offset,y_px:121.5+native_id*7.31-offset,score:.9,coordinate_available:true}))};}
function canvas(){const arcs=[],lines=[],images=[],texts=[];let start;
 const ctx={scale(){},drawImage(...args){images.push(args);},beginPath(){},moveTo(x,y){start=[x,y];},lineTo(x,y){lines.push([start,[x,y]]);},stroke(){},arc(x,y,r){arcs.push({x,y,r,color:this.fillStyle});},fill(){},strokeText(){},fillText(...args){texts.push(args);}};
 return {arcs,lines,images,texts,dataset:{},clientWidth:180,clientHeight:360,getContext:()=>ctx};
}
function draw(library,input=model(library),options={}){const target=canvas(),result=drawPoseModel(target,image,library,input,{scheme:scheme(library),color:'#267d78',...options});return {target,result,input};}

for(const library of libraries)test(`${library} native canvas draws its own original coordinates and native IDs`,()=>{
 const {target,result,input}=draw(library);
 assert.equal(result.pointCount,counts[library]);assert.equal(result.edgeCount,scheme(library).edges.length);
 assert.deepEqual(target.arcs.map(({x,y})=>[x,y]),input.points.map(p=>[p.x_px,p.y_px]));
 assert.deepEqual(result.nativeIds,input.points.map(p=>p.native_id));assert.equal(target.images.length,1);
 assert.equal(target.dataset.library,library);assert.equal(target.dataset.pointMode,'native');
 assert.equal(target.dataset.pointCount,String(counts[library]));assert.equal(target.dataset.edgeCount,String(result.edgeCount));
 assert.deepEqual(JSON.parse(target.dataset.nativeIds),result.nativeIds);
 assert.equal(POSE_SCHEMAS[library].expected,counts[library]);
});

test('same COCO topology never substitutes MMPose points for independent DeeperCut points',()=>{
 const mm=draw('mmpose'),dc=draw('deepercut');assert.deepEqual(mm.result.nativeIds,dc.result.nativeIds);
 assert.notDeepEqual(mm.target.arcs.map(p=>[p.x,p.y]),dc.target.arcs.map(p=>[p.x,p.y]));
 assert.deepEqual(dc.target.arcs.map(p=>[p.x,p.y]),dc.input.points.map(p=>[p.x_px,p.y_px]));
});
test('common view uses the requested native mapping and keeps each estimator coordinates independent',()=>{
 const traces=[];
 for(const library of libraries){const input=model(library),s=scheme(library),{target,result}=draw(library,input,{pointMode:'common'});
  assert.equal(result.pointCount,12);assert.equal(result.edgeCount,12);
  assert.deepEqual([...result.nativeIds].sort((a,b)=>a-b),[...s.common_ids].sort((a,b)=>a-b));
  const expected=input.points.filter(p=>s.common_ids.includes(p.native_id));
  assert.deepEqual(target.arcs.map(p=>[p.x,p.y]),expected.map(p=>[p.x_px,p.y_px]));
  const data=poseDrawingData(library,input,s,{pointMode:'common',width:576,height:1024});
  assert.deepEqual(data.edges,commonEdges.map(([a,b])=>[s.common_map[a],s.common_map[b]]));
  traces.push(JSON.stringify(target.arcs.map(p=>[p.x,p.y])));
 }
 assert.equal(new Set(traces).size,4);
});
test('native MediaPipe and OpenPose preserve face, coarse hand and foot points instead of common-12 projection',()=>{
 const mp=draw('mediapipe').result.nativeIds,op=draw('openpose').result.nativeIds,mm=draw('mmpose').result.nativeIds;
 for(const id of [0,1,7,9,10,17,19,21,29,30,31,32])assert.ok(mp.includes(id));
 for(const id of [0,1,8,15,16,17,18,19,20,21,22,23,24])assert.ok(op.includes(id));
 assert.equal(mm.length,17);assert.ok(!mm.includes(17));
});
test('invalid or off-image points cannot acquire another model coordinates as fallback',()=>{
 const input=model('mmpose');
 input.points[0].x_px=-1;input.points[1].x_px=576;input.points[2].y_px=1024;input.points[3].y_px=NaN;input.points[4].coordinate_available=false;
 input.points.push({native_id:99,x_px:10,y_px:20,coordinate_available:true},{native_id:'5',x_px:10,y_px:20,coordinate_available:true},{native_id:true,x_px:10,y_px:20,coordinate_available:true});
 const before=structuredClone(input),data=poseDrawingData('mmpose',input,scheme('mmpose'),{width:576,height:1024});
 assert.deepEqual(data.points.map(p=>p.native_id),Array.from({length:12},(_,i)=>i+5));
 const ids=new Set(data.points.map(p=>p.native_id));assert.ok(data.edges.every(([a,b])=>ids.has(a)&&ids.has(b)));
 assert.deepEqual(input,before);
});
test('wrong library identity or schema is rejected before any points reach a canvas',()=>{
 const wrong=model('openpose'),target=canvas();
 assert.throws(()=>drawPoseModel(target,image,'mediapipe',wrong,{scheme:scheme('mediapipe')}),/kütüphane/i);assert.equal(target.arcs.length,0);
 assert.throws(()=>poseDrawingData('mediapipe',model('mediapipe'),scheme('mmpose'),{width:576,height:1024}),/şema|schema/i);
 assert.throws(()=>poseDrawingData('unrecognized',model('mmpose'),scheme('mmpose'),{width:576,height:1024}));
});
test('legacy records without an optional library tag still use only their supplied points',()=>{
 const input=model('openpose');delete input.library;const {target,result}=draw('openpose',input);
 assert.equal(result.pointCount,25);assert.deepEqual(target.arcs.map(p=>[p.x,p.y]),input.points.map(p=>[p.x_px,p.y_px]));
});
test('raw, hidden or failed overlays produce zero dots while preserving source-image display',()=>{
 for(const options of [{raw:true},{showPoints:false}]){const {target,result}=draw('mediapipe',model('mediapipe'),options);assert.equal(result.pointCount,0);assert.equal(target.arcs.length,0);assert.equal(target.images.length,1);}
 for(const detection_status of ['ERROR','CANCELLED']){const input={...model('mmpose'),detection_status},{target,result}=draw('mmpose',input);assert.equal(result.pointCount,0);assert.equal(target.arcs.length,0);}
});
test('low-score highlighting never removes or changes native coordinates',()=>{
 const input=model('openpose');input.points[0].score=.01;
 const highlighted=draw('openpose',input),normal=draw('openpose',input,{showLowScore:false});
 assert.equal(highlighted.result.pointCount,25);assert.deepEqual(highlighted.target.arcs.map(p=>[p.x,p.y]),normal.target.arcs.map(p=>[p.x,p.y]));
 assert.equal(highlighted.target.arcs[0].color,'#e8a23c');assert.equal(normal.target.arcs[0].color,'#267d78');
});
test('drawing does not mutate input schemas, scores, IDs or source coordinates',()=>{
 const input=model('mediapipe'),s=scheme('mediapipe'),before=structuredClone({input,s});
 for(const point of input.points)Object.freeze(point);Object.freeze(input.points);Object.freeze(input);
 drawPoseModel(canvas(),image,'mediapipe',input,{scheme:s,showIds:true,pointMode:'common'});
 assert.deepEqual({input,s},before);
});

test('reusing a canvas with a wrong model or schema clears old pixels and point metadata before rejection',()=>{
 for(const wrong of ['library','schema']){
  const target=canvas(),dimensionWrites=[];let width=0,height=0;
  const resetBitmap=()=>{target.arcs.length=0;target.lines.length=0;target.images.length=0;};
  Object.defineProperties(target,{
   width:{get:()=>width,set:value=>{width=value;dimensionWrites.push('width');resetBitmap();}},
   height:{get:()=>height,set:value=>{height=value;dimensionWrites.push('height');resetBitmap();}},
  });
  drawPoseModel(target,image,'mediapipe',model('mediapipe'),{scheme:scheme('mediapipe')});
  assert.equal(target.arcs.length,33);assert.equal(target.dataset.pointCount,'33');
  const priorWrites=dimensionWrites.length;
  assert.throws(()=>drawPoseModel(target,image,'mediapipe',model(wrong==='library'?'openpose':'mediapipe'),{scheme:scheme(wrong==='schema'?'mmpose':'mediapipe')}));
  assert.equal(target.arcs.length,0,`${wrong}: previous model pixels must not remain`);
  assert.equal(target.dataset.pointCount,'0');assert.equal(target.dataset.edgeCount,'0');
  assert.deepEqual(JSON.parse(target.dataset.nativeIds),[]);
  assert.deepEqual(new Set(dimensionWrites.slice(priorWrites)),new Set(['width','height']));
 }
});
test('explicit empty or null library tags are rejected while absent legacy tags remain supported',()=>{
 for(const library of ['',null]){
  const input={...model('mediapipe'),library};
  assert.throws(()=>poseDrawingData('mediapipe',input,scheme('mediapipe'),{width:576,height:1024}),/kütüphane/i);
 }
 const legacy=model('mediapipe');delete legacy.library;
 assert.equal(poseDrawingData('mediapipe',legacy,scheme('mediapipe'),{width:576,height:1024}).points.length,33);
});

test('legacy model native_expected prevents a MediaPipe result being drawn in an OpenPose panel',()=>{
 const legacy=model('mediapipe');delete legacy.library;
 // Without the optional library tag, several MP IDs would otherwise fit inside
 // BODY_25 and create a plausible but wrong OpenPose skeleton.
 assert.throws(()=>poseDrawingData('openpose',legacy,scheme('openpose'),{width:576,height:1024}),/şema|kütüphane|nokta/i);
 const data=poseDrawingData('mediapipe',legacy,scheme('mediapipe'),{width:576,height:1024});
 assert.equal(data.points.length,33);
 assert.deepEqual(data.points.map(p=>[p.x_px,p.y_px]),legacy.points.map(p=>[p.x_px,p.y_px]));
});
