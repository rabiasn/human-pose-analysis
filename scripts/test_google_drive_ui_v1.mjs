// Drive UI behavior only. Network, clocks and DOM are isolated; no account or video is used.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';

const source=await readFile(new URL('../app/pose_comparison_v1/google_drive_ui_v1.js',import.meta.url),'utf8');
const html=await readFile(new URL('../app/pose_comparison_v1/index.html',import.meta.url),'utf8');
const documentIds=new Set([...html.matchAll(/\bid="([^"]+)"/g)].map(match=>match[1]));
const {createDriveImportController,createVideoSourceController,driveByteLabel}=await import('data:text/javascript;base64,'+Buffer.from(source).toString('base64'));
class Element {
  constructor(){this.hidden=false;this.disabled=false;this.open=false;this.textContent='';this.children=[];this.style={};this.attributes=new Map();this.listeners=new Map();this.classes=new Set();this.files=[];this.value='';this.classList={toggle:(name,on)=>on?this.classes.add(name):this.classes.delete(name)};}
  addEventListener(type,callback){const list=this.listeners.get(type)||[];list.push(callback);this.listeners.set(type,list);}
  async emit(type,event={}){for(const callback of this.listeners.get(type)||[])await callback({target:this,...event});}
  async click(){await this.emit('click');}
  showModal(){this.open=true;}
  close(){this.open=false;return this.emit('close');}
  replaceChildren(...items){this.children=[...items];}
  append(item){this.children.push(item);}
  setAttribute(name,value){this.attributes.set(name,String(value));}
  removeAttribute(name){this.attributes.delete(name);}
}
function fixture(t,overrides={}){
  const elements=new Map(),intervals=new Map(),calls=[],imported=[],toasts=[],events=[],popups=[];
  const native={document:globalThis.document,window:globalThis.window,setInterval:globalThis.setInterval,clearInterval:globalThis.clearInterval};
  globalThis.document={getElementById:id=>{if(!documentIds.has(id))return null;if(!elements.has(id))elements.set(id,new Element());return elements.get(id);},createElement:()=>new Element()};
  let next=0;
  globalThis.setInterval=callback=>{intervals.set(++next,callback);return next;};
  globalThis.clearInterval=id=>intervals.delete(id);
  let blocked=false;
  globalThis.window={open:(url,name,features)=>{events.push('popup');if(blocked)return null;const popup={opener:{},closed:false,url,name,features,location:{replace:target=>{popup.url=target;}},focus:()=>{},close:()=>{popup.closed=true;}};popups.push(popup);return popup;}};
  t.after(()=>{Object.assign(globalThis,native);});
  const state={status:'idle',configured:false,imported:[],errors:[],...overrides};
  let fail=null,custom=null;
  const controller=createDriveImportController({
    api:async(path,body)=>{calls.push({path,body});events.push(path);if(fail)throw fail;if(custom)return custom(path,body);if(path==='/api/drive/status')return structuredClone(state);if(path==='/api/drive/videos')return {videos:state.imported.map(item=>({...item,duration:3}))};if(path==='/api/drive/start'){state.status='awaiting_authorization';return {authorization_url:'https://accounts.google.com/o/oauth2/v2/auth?state=fake-test-only',browser_opened:body?.open_browser!==false};}if(path==='/api/drive/cancel'){state.status='cancelled';return structuredClone(state);}throw new Error('Unexpected request '+path);},
    toast:message=>toasts.push(message),
    onImported:(videos,ids)=>imported.push({videos,ids}),
  });
  return {get:id=>globalThis.document.getElementById(id),state,controller,calls,imported,toasts,intervals,events,popups,setBlocked:value=>{blocked=value;},setFail:error=>{fail=error;},setApi:handler=>{custom=handler;}};
}

test('missing publisher configuration disables selection without asking consumers to configure Google',async t=>{
  const f=fixture(t);await f.controller.open();
  assert.equal(f.get('drive-import-dialog').open,true);
  assert.equal(f.get('drive-import-start').disabled,true);
  assert.match(f.get('drive-import-message').textContent,/yayıncı tarafından etkinleştirilmemiş/);
  assert.match(f.get('drive-import-message').textContent,/Kendi hesabınızda bir uygulama ayarı yapmanız gerekmiyor/);
  assert.doesNotMatch(f.get('drive-import-message').textContent,/Cloud|JSON/);
  assert.deepEqual(f.calls.map(item=>item.path),['/api/drive/status']);
});
test('download progress reports received bytes and never invents a percentage for unknown size',async t=>{
  const f=fixture(t,{configured:true,status:'downloading',current_name:'bebek.mp4',bytes_downloaded:1024,bytes_total:4096,total_files:2,processed_files:0});
  await f.controller.refresh();
  assert.equal(f.get('drive-import-track').attributes.get('aria-valuenow'),'25');
  assert.equal(f.get('drive-import-fill').style.width,'25%');
  assert.equal(f.get('drive-import-progress').hidden,false);
  assert.match(f.get('drive-import-bytes').textContent,/1 KB.*4 KB/);
  f.state.bytes_total=null;await f.controller.refresh();
  assert.equal(f.get('drive-import-track').attributes.has('aria-valuenow'),false);
  assert.equal(f.get('drive-import-progress').classes.has('is-indeterminate'),true);
});
test('active transfer keeps polling when dialog closes and stops once completed',async t=>{
  const f=fixture(t,{configured:true,status:'downloading'});await f.controller.open();
  assert.equal(f.intervals.size,1);await f.get('drive-import-close').click();
  assert.equal(f.get('drive-import-dialog').open,false);assert.equal(f.intervals.size,1);
  f.state.status='completed';await f.controller.refresh();assert.equal(f.intervals.size,0);
});
test('newly imported videos reach the existing video list once, without submitting an analysis job',async t=>{
  const f=fixture(t,{configured:true,status:'downloading',imported:[{video_id:'one',name:'ilk.mp4'}]});
  await f.controller.refresh();await f.controller.refresh();
  f.state.imported.push({video_id:'two',name:'ikinci.mp4'});await f.controller.refresh();
  assert.deepEqual(f.imported.map(item=>item.ids),[['one'],['two']]);
  assert.equal(f.imported[1].videos.length,2);
  assert.equal(f.toasts.length,2);
  assert.equal(f.calls.some(item=>/queue|annotations|movements/.test(item.path)),false);
});
test('filenames and server failure details stay plain text in rendered lists',async t=>{
  const f=fixture(t,{configured:true,status:'partial',imported:[{video_id:'one',name:'<img src=x onerror=alert(1)>.mp4'}],errors:['<script>not markup</script>']});
  await f.controller.refresh();const items=f.get('drive-import-files').children;
  assert.equal(items.length,2);assert.match(items[0].textContent,/<img src=x/);
  assert.equal(items[1].textContent,'<script>not markup</script>');
  assert.equal(items[0].children.length,0);assert.equal(items[1].children.length,0);
});
test('cancel action re-enables selection while preserving already imported videos',async t=>{
  const f=fixture(t,{configured:true,status:'downloading',imported:[{video_id:'one',name:'ilk.mp4'}]});
  await f.controller.refresh();await f.get('drive-import-cancel').click();
  assert.equal(f.get('drive-import-start').disabled,false);
  assert.equal(f.get('drive-import-cancel').hidden,true);
  assert.equal(f.get('drive-import-files').children.length,1);
  assert.equal(f.imported.length,1);
});
test('configured publisher application enables file choice without claiming account authentication',async t=>{
  const f=fixture(t,{configured:true,configuration_source:'publisher'});await f.controller.open();
  assert.equal(f.get('drive-import-start').disabled,false);
  assert.match(f.get('drive-import-message').textContent,/Varsayılan tarayıcınızda Google hesabınızı/);
  assert.doesNotMatch(f.get('drive-import-message').textContent,/Bağlantı hazır|bağlandı|oturum açıldı/);
  assert.equal(f.calls.some(item=>item.path==='/api/drive/configure'),false);
  assert.equal(f.calls.some(item=>item.path==='/api/drive/start'),false);
});
test('consumer HTML has no OAuth upload, Google Cloud tutorial or application identity controls',()=>{
  const modal=html.match(/<dialog id="drive-import-dialog"[\s\S]*?<\/dialog>/)?.[0];
  assert.ok(modal);
  assert.doesNotMatch(modal,/drive-config|drive-import-setup|drive-import-settings|OAuth|Cloud Console|\.json/i);
  assert.match(modal,/Drive’dan dosya seç/);
  for(const id of ['drive-config-file','drive-config-trigger','drive-import-settings','drive-import-setup'])assert.equal(documentIds.has(id),false);
});
test('invalid publisher configuration reports the application problem without asking consumers to repair it',async t=>{
  const f=fixture(t,{status:'error',configured:false,configuration_source:'invalid_publisher'});
  await f.controller.open({autoStart:true});
  assert.match(f.get('drive-import-message').textContent,/uygulama ayarı hatası var/);
  assert.match(f.get('drive-import-message').textContent,/Kendi hesabınızda değişiklik yapmanız gerekmiyor/);
  assert.equal(f.get('drive-import-start').disabled,true);
  assert.equal(f.calls.some(item=>item.path!=='/api/drive/status'),false);
});
test('missing server endpoint gives an actionable restart message rather than claiming connection',async t=>{
  const f=fixture(t);f.setFail(Object.assign(new Error('not found'),{status:404}));
  await f.controller.refresh();assert.equal(f.get('drive-import-error').hidden,false);
  assert.match(f.get('drive-import-error').textContent,/sunucuyu.*yeniden başlatın/);
  assert.equal(f.imported.length,0);
});
test('successful refresh clears a recovered connection error',async t=>{
  const f=fixture(t,{configured:true});f.setFail(new Error('Connection interrupted'));
  await f.controller.refresh();assert.equal(f.get('drive-import-error').hidden,false);
  f.setFail(null);await f.controller.refresh();
  assert.equal(f.get('drive-import-error').hidden,true);
  assert.equal(f.get('drive-import-error').textContent,'');
});
test('ordinary status refresh preserves an actionable file-choice error',async t=>{
  const f=fixture(t,{configured:true});await f.controller.refresh();
  f.setApi(path=>{
    if(path==='/api/drive/start')throw new Error('Dosya seçimi başlatılamadı; yeniden deneyin.');
    if(path==='/api/drive/status')return structuredClone(f.state);
    throw new Error('Unexpected request '+path);
  });
  await f.controller.open({autoStart:true});const message=f.get('drive-import-error').textContent;
  assert.match(message,/Dosya seçimi başlatılamadı/);
  await f.controller.refresh();assert.equal(f.get('drive-import-error').textContent,message);
  assert.equal(f.get('drive-import-error').hidden,false);
});
test('overlapping refresh calls do not fetch or announce the same transfer concurrently',async t=>{
  const f=fixture(t,{configured:true,status:'downloading'});let release;
  f.setApi(path=>{assert.equal(path,'/api/drive/status');return new Promise(resolve=>{release=resolve;});});
  const first=f.controller.refresh();await f.controller.refresh();assert.equal(f.calls.length,1);
  release({...f.state});await first;
});
test('byte formatter preserves unknown and zero values',()=>{
  assert.equal(driveByteLabel(null),'—');assert.equal(driveByteLabel(-1),'—');
  assert.equal(driveByteLabel(0),'0 B');assert.equal(driveByteLabel(1024),'1 KB');
  assert.equal(driveByteLabel(1024**3),'1 GB');
});

test('Video ekle asks for a source and dispatches only the chosen source',async t=>{
  const f=fixture(t);let computer=0,drive=0;
  createVideoSourceController({onComputer:()=>{computer++;},onDrive:()=>{drive++;}});
  await f.get('upload-trigger').click();assert.equal(f.get('upload-source-dialog').open,true);
  await f.get('upload-source-computer').click();assert.equal(computer,1);assert.equal(drive,0);
  assert.equal(f.get('upload-source-dialog').open,false);
  await f.get('upload-trigger').click();await f.get('upload-source-drive').click();
  assert.equal(computer,1);assert.equal(drive,1);assert.equal(f.get('upload-source-dialog').open,false);
  assert.equal(f.calls.length,0);
});
test('Drive selection always opens the system browser without an embedded popup',async t=>{
  const f=fixture(t,{configured:true});await f.controller.refresh();await f.controller.open({autoStart:true});
  const starts=f.calls.filter(call=>call.path==='/api/drive/start');
  assert.equal(starts.length,1);assert.deepEqual(starts[0].body,{open_browser:true});
  assert.equal(f.popups.length,0);
  assert.equal(f.state.status,'awaiting_authorization');
  assert.equal(f.get('drive-import-start').disabled,false);
  assert.equal(f.get('drive-import-start').textContent,'Seçimi yeniden aç');
  assert.match(f.get('drive-import-message').textContent,/Varsayılan tarayıcınızda/);
});
test('browser popup blocking does not affect the system-browser flow',async t=>{
  const f=fixture(t,{configured:true});await f.controller.refresh();f.setBlocked(true);await f.controller.open({autoStart:true});
  const starts=f.calls.filter(call=>call.path==='/api/drive/start');
  assert.equal(starts.length,1);assert.deepEqual(starts[0].body,{open_browser:true});
  assert.equal(f.popups.length,0);assert.equal(f.get('drive-import-error').hidden,true);
});
test('cold Drive opening without publisher configuration never opens a blank window',async t=>{
  const f=fixture(t);await f.controller.open({autoStart:true});
  assert.equal(f.calls.some(call=>call.path==='/api/drive/start'),false);
  assert.equal(f.calls.some(call=>call.path==='/api/drive/configure'),false);
  assert.equal(f.popups.length,0);assert.equal(f.get('drive-import-start').disabled,true);
});
test('reopening the dialog preserves an existing pending Google selection',async t=>{
  const f=fixture(t,{configured:true,status:'awaiting_authorization'});
  await f.controller.open({autoStart:true});
  assert.deepEqual(f.calls.map(call=>call.path),['/api/drive/status']);
  assert.equal(f.get('drive-import-start').textContent,'Seçimi yeniden aç');
  assert.equal(f.get('drive-import-cancel').hidden,false);
});
test('explicitly reopening selection cancels the old pending choice and starts once',async t=>{
  const f=fixture(t,{configured:true,status:'awaiting_authorization'});await f.controller.refresh();
  f.calls.length=0;await f.get('drive-import-start').click();
  assert.deepEqual(f.calls.map(call=>call.path),['/api/drive/cancel','/api/drive/start','/api/drive/status']);
  assert.deepEqual(f.calls[1].body,{open_browser:true});
  assert.equal(f.state.status,'awaiting_authorization');
  assert.equal(f.get('drive-import-start').disabled,false);
});
test('repeated clicks cannot create simultaneous Google selections',async t=>{
  const f=fixture(t,{configured:true,status:'awaiting_authorization'});await f.controller.refresh();
  let release;f.setApi(path=>{
    if(path==='/api/drive/cancel')return new Promise(resolve=>{release=()=>{f.state.status='cancelled';resolve(structuredClone(f.state));};});
    if(path==='/api/drive/start'){f.state.status='awaiting_authorization';return {browser_opened:true};}
    if(path==='/api/drive/status')return structuredClone(f.state);
    throw new Error('Unexpected call');
  });
  const first=f.get('drive-import-start').click();await f.get('drive-import-start').click();
  assert.equal(f.calls.filter(call=>call.path==='/api/drive/cancel').length,1);
  release();await first;
  assert.equal(f.calls.filter(call=>call.path==='/api/drive/start').length,1);
});
test('an active download cannot be restarted through the selection button',async t=>{
  const f=fixture(t,{configured:true,status:'downloading'});await f.controller.refresh();
  assert.equal(f.get('drive-import-start').disabled,true);await f.get('drive-import-start').click();
  assert.equal(f.calls.some(call=>call.path==='/api/drive/start'||call.path==='/api/drive/cancel'),false);
});
test('failure to open the default browser clears pending authorization and gives a useful error',async t=>{
  const f=fixture(t,{configured:true});await f.controller.refresh();
  f.setApi(path=>{
    if(path==='/api/drive/start'){f.state.status='awaiting_authorization';return {browser_opened:false};}
    if(path==='/api/drive/cancel'){f.state.status='cancelled';return structuredClone(f.state);}
    throw new Error('Unexpected call '+path);
  });
  await f.get('drive-import-start').click();
  assert.equal(f.state.status,'cancelled');
  assert.equal(f.get('drive-import-start').disabled,false);
  assert.match(f.get('drive-import-error').textContent,/Varsayılan tarayıcı açılamadı/);
});
test('a stale background status cannot overwrite a newly started Google selection',async t=>{
  const f=fixture(t,{configured:true});await f.controller.refresh();
  let release,statusCalls=0;
  f.setApi(path=>{
    if(path==='/api/drive/status'){
      if(++statusCalls===1)return new Promise(resolve=>{release=()=>resolve({...f.state,status:'idle'});});
      return structuredClone(f.state);
    }
    if(path==='/api/drive/start'){f.state.status='awaiting_authorization';return {browser_opened:true};}
    throw new Error('Unexpected call '+path);
  });
  const old=f.controller.refresh();await f.get('drive-import-start').click();release();await old;
  assert.equal(f.get('drive-import-start').textContent,'Seçimi yeniden aç');
  assert.equal(f.get('drive-import-start').disabled,false);
});
