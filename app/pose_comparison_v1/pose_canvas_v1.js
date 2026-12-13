// Each panel receives its own native output. Common IDs are used only on request.
export const POSE_SCHEMAS = Object.freeze({
  mediapipe: {expected:33,label:'Pose · 33 nokta',detail:'11 yüz, 12 gövde, 6 el ucu ve 4 ek ayak noktası.'},
  openpose: {expected:25,label:'BODY_25 · 25 nokta',detail:'5 yüz, 14 gövde ve 6 ek ayak noktası. Ayrıntılı el/yüz modeli çalıştırılmadı.'},
  mmpose: {expected:17,label:'COCO · 17 nokta',detail:'5 yüz ve 12 gövde noktası. Ayrıntılı el/ayak noktası yok.'},
  deepercut: {expected:17,label:'COCO · 17 nokta',detail:'5 yüz ve 12 gövde noktası. Bağlantı şeması MMPose ile aynı, tahmini bağımsız.'},
});
const COMMON_EDGES = [[11,12],[11,13],[13,15],[12,14],[14,16],[11,23],[12,24],[23,24],[23,25],[25,27],[24,26],[26,28]];
export function poseDrawingData(library,model,scheme,{pointMode='native',width,height}={}) {
  const native=POSE_SCHEMAS[library];
  if(!native||!scheme||scheme.expected!==native.expected)throw new Error('Kütüphane ve nokta şeması uyuşmuyor; çizim durduruldu.');
  if(model&&Object.hasOwn(model,'library')&&model.library!==library)throw new Error('Başka bir kütüphaneye ait noktalar bu panelde gösterilmedi.');
  if(model?.native_expected!=null&&model.native_expected!==native.expected)throw new Error('Sonucun nokta şeması bu kütüphaneyle uyuşmuyor; çizim durduruldu.');
  const points=new Map((Array.isArray(model?.points)?model.points:[]).filter(p=>
    p.coordinate_available===true&&Number.isFinite(p.x_px)&&Number.isFinite(p.y_px)&&
    Number.isInteger(p.native_id)&&p.native_id>=0&&p.native_id<scheme.expected&&
    p.x_px>=0&&p.y_px>=0&&p.x_px<width&&p.y_px<height&&
    (pointMode!=='common'||scheme.common_ids.includes(p.native_id))).map(p=>[p.native_id,p]));
  const edges=pointMode==='common'?COMMON_EDGES.map(([a,b])=>[scheme.common_map[a],scheme.common_map[b]]):scheme.edges;
  return {points:[...points.values()],edges:edges.filter(([a,b])=>points.has(a)&&points.has(b))};
}
export function drawPoseModel(canvas,image,library,model,{scheme,color='#4776a2',pointMode='native',showPoints=true,showIds=false,showLowScore=true,raw=false,large=false}={}) {
  const width=image.naturalWidth,height=image.naturalHeight,max=large?2560:1280,ratio=Math.min(1,max/Math.max(width,height));
  // Reset before validation as well: an invalid update cannot leave old points behind.
  canvas.width=Math.max(1,Math.round(width*ratio));canvas.height=Math.max(1,Math.round(height*ratio));
  if(canvas.dataset){canvas.dataset.library=library;canvas.dataset.pointMode=pointMode;canvas.dataset.pointCount='0';canvas.dataset.edgeCount='0';canvas.dataset.nativeIds='[]';}
  const data=raw||!showPoints||!model||['ERROR','CANCELLED'].includes(model.detection_status)
    ?{points:[],edges:[]}:poseDrawingData(library,model,scheme,{pointMode,width,height});
  const ctx=canvas.getContext('2d');ctx.scale(canvas.width/width,canvas.height/height);ctx.drawImage(image,0,0,width,height);
  const valid=new Map(data.points.map(p=>[p.native_id,p]));
  const scale=Math.max(.05,Math.min(canvas.clientWidth/width,canvas.clientHeight/height)),unit=1/scale;
  ctx.lineCap='round';ctx.lineJoin='round';ctx.lineWidth=1.25*unit;ctx.strokeStyle=color;
  for(const [a,b] of data.edges){ctx.beginPath();ctx.moveTo(valid.get(a).x_px,valid.get(a).y_px);ctx.lineTo(valid.get(b).x_px,valid.get(b).y_px);ctx.stroke();}
  for(const [id,p] of valid){
    const low=showLowScore&&Number.isFinite(p.score)&&scheme.low_score_level!=null&&p.score<scheme.low_score_level;
    ctx.fillStyle=low?'#e8a23c':color;ctx.strokeStyle='#fff';ctx.lineWidth=.7*unit;ctx.beginPath();ctx.arc(p.x_px,p.y_px,2.5*unit,0,2*Math.PI);ctx.fill();ctx.stroke();
    if(showIds){ctx.font=`${8.5*unit}px -apple-system,BlinkMacSystemFont,sans-serif`;ctx.lineWidth=2.2*unit;ctx.strokeStyle='rgba(255,255,255,.88)';ctx.fillStyle='#262a2c';ctx.strokeText(id,p.x_px+3.5*unit,p.y_px-3*unit);ctx.fillText(id,p.x_px+3.5*unit,p.y_px-3*unit);}
  }
  const result={pointCount:data.points.length,edgeCount:data.edges.length,nativeIds:data.points.map(p=>p.native_id)};
  if(canvas.dataset){canvas.dataset.library=library;canvas.dataset.pointMode=pointMode;canvas.dataset.pointCount=String(result.pointCount);canvas.dataset.edgeCount=String(result.edgeCount);canvas.dataset.nativeIds=JSON.stringify(result.nativeIds);}
  return result;
}
