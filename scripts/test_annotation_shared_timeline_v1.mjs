// Shared timeline/controller behavior. DOM, videos and persistence are isolated.
import assert from 'node:assert/strict';
import test from 'node:test';
import {readFile} from 'node:fs/promises';
import {createAnnotationTimeline} from '../app/pose_comparison_v1/annotation_timeline_v1.js';

const timelineURL=new URL('../app/pose_comparison_v1/annotation_timeline_v1.js',import.meta.url);
const controllerSource=(await readFile(new URL('../app/pose_comparison_v1/annotations.js',import.meta.url),'utf8'))
  .replace("from '/annotation_timeline_v1.js'",`from '${timelineURL.href}'`);
const {createAnnotationController}=await import('data:text/javascript;base64,'+Buffer.from(controllerSource).toString('base64'));

class Element {
  constructor(tag='div',owner){
    this.tagName=tag.toUpperCase();this.owner=owner;this.parentElement=null;this.children=[];this.className='';this.dataset={};this.attributes=new Map();this.listeners=new Map();
    this.hidden=false;this.disabled=false;this.open=false;this.value='';this.textContent='';this.currentTime=0;this.scrollLeft=0;this.clientWidth=800;
    this.style={setProperty:(name,value)=>{this.style[name]=String(value);}};
    this.classList={
      contains:name=>this.className.split(/\s+/).includes(name),
      add:(...names)=>{this.className=[...new Set([...this.className.split(/\s+/).filter(Boolean),...names])].join(' ');},
      remove:(...names)=>{this.className=this.className.split(/\s+/).filter(name=>name&&!names.includes(name)).join(' ');},
      toggle:(name,force)=>{const enabled=force??!this.classList.contains(name);enabled?this.classList.add(name):this.classList.remove(name);return enabled;},
    };
  }
  append(...items){for(const item of items){item.parentElement=this;this.children.push(item);}}
  replaceChildren(...items){for(const child of this.children)child.parentElement=null;this.children=[];this.append(...items);}
  setAttribute(name,value){this.attributes.set(name,String(value));if(name==='id')this.id=String(value);}
  getAttribute(name){return this.attributes.get(name)??null;}
  removeAttribute(name){this.attributes.delete(name);}
  matches(selector){
    if(selector.startsWith('.'))return this.classList.contains(selector.slice(1));
    const attr=/^\[data-([a-z-]+)\]$/.exec(selector);if(attr)return Object.hasOwn(this.dataset,attr[1].replace(/-([a-z])/g,(_,c)=>c.toUpperCase()));
    return this.tagName.toLowerCase()===selector.toLowerCase();
  }
  querySelectorAll(selector){const options=selector.split(',').map(x=>x.trim()),found=[];for(const child of this.children){if(options.some(option=>child.matches(option)))found.push(child);found.push(...child.querySelectorAll(selector));}return found;}
  querySelector(selector){return this.querySelectorAll(selector)[0]??null;}
  closest(selector){for(let node=this;node;node=node.parentElement)if(node.matches(selector))return node;return null;}
  contains(node){for(let item=node;item;item=item.parentElement)if(item===this)return true;return false;}
  getBoundingClientRect(){return {left:100,top:0,width:500,height:100,right:600,bottom:100};}
  addEventListener(type,callback){const listeners=this.listeners.get(type)||[];listeners.push(callback);this.listeners.set(type,listeners);}
  removeEventListener(type,callback){this.listeners.set(type,(this.listeners.get(type)||[]).filter(item=>item!==callback));}
  async emit(type,properties={}){const event={target:this,button:0,pointerId:1,preventDefault(){},stopPropagation(){},...properties};for(const callback of this.listeners.get(type)||[])await callback(event);return event;}
  async click(){if(!this.disabled)await this.emit('click');}
  setPointerCapture(){}
  releasePointerCapture(){}
  focus(){this.owner.activeElement=this;}
  pause(){}
  load(){}
  showModal(){this.open=true;}
  close(){this.open=false;void this.emit('close');}
  reset(){
    // For type=hidden inputs, assigning .value also changes the reset default.
    // Native form.reset() therefore leaves those values; the controller must
    // explicitly clear its hidden range fields after a successful save.
    this.owner.getElementById('annotation-notes').value='';
  }
}
const movements=[{id:'m1',name:'Hareket 1',color:'#aa2233',revision:1},{id:'m2',name:'Hareket 2',color:'#6644aa',revision:1},{id:'m3',name:'Hareket 3',color:'#227755',revision:1}];
const records=[{id:'r1',movement_id:'m1',label:'Hareket 1',movement_color:'#aa2233',start_sec:1.125,end_sec:3.578,notes:'Özgün kayıt',revision:2},
  {id:'r2',movement_id:'m2',label:'Hareket 2',movement_color:'#6644aa',start_sec:2,end_sec:4,notes:'',revision:1},
  {id:'r3',movement_id:'m3',label:'Hareket 3',movement_color:'#227755',start_sec:6,end_sec:8,notes:'',revision:1}];
async function settle(){for(let i=0;i<8;i++)await Promise.resolve();}
function fixture(t){
  const native={document:globalThis.document,window:globalThis.window,getComputedStyle:globalThis.getComputedStyle,ResizeObserver:globalThis.ResizeObserver};
  const elements=new Map(),selectors=new Map();
  const doc={activeElement:null,createElement:tag=>new Element(tag,doc),getElementById:id=>{if(!elements.has(id)){const e=new Element(id==='annotation-form'?'form':'div',doc);e.id=id;elements.set(id,e);}return elements.get(id);},querySelector:selector=>{if(!selectors.has(selector))selectors.set(selector,new Element('div',doc));return selectors.get(selector);}};
  globalThis.document=doc;globalThis.window={addEventListener(){}};globalThis.getComputedStyle=()=>({getPropertyValue:()=> '0'});globalThis.ResizeObserver=undefined;
  t.after(()=>Object.assign(globalThis,native));
  return {doc,get:id=>doc.getElementById(id)};
}
function timelineFixture(t,overrides={}){
  const f=fixture(t),root=f.get('timeline-root'),drafts=[],selected=[],seeks=[];
  const data={duration:10,fps:30,movements:structuredClone(movements),records:structuredClone(records),activeMovementId:'m1',selection:null,currentTime:0,disabled:false,...overrides};
  let timeline;
  timeline=createAnnotationTimeline(root,{onDraft:selection=>{drafts.push(selection);data.selection=selection;timeline.setData(data);},onSelect:record=>selected.push(record),onSeek:time=>seeks.push(time)});
  timeline.setData(data);return {...f,root,timeline,data,drafts,selected,seeks};
}
function key(key,extras={}){return {key,code:key,shiftKey:false,...extras};}
function selectButton(f,id){return f.get('annotation-movement-list').querySelectorAll('.annotation-movement-select').find(button=>button.getAttribute('aria-label')===`${movements.find(item=>item.id===id).name} hareketini seç`);}
async function controllerFixture(t,initialRecords=[]){
  const f=fixture(t),calls=[],toasts=[],catalog=structuredClone(movements);let stored=structuredClone(initialRecords);
  const video={video_id:'v1',name:'fixture.mp4',duration_sec:10,fps:30,media_url:'/fixture.mp4'};
  const controller=createAnnotationController({toast:message=>toasts.push(message),onModeChange(){},api:async(path,body)=>{
    calls.push({path,body});
    if(path==='/api/annotation-movements'&&body===undefined)return {movements:structuredClone(catalog)};
    if(path==='/api/annotation-movements'&&body!==undefined){const movement={id:'m4',name:'Hareket 4',color:'#bb7733',revision:1};catalog.push(movement);return {movement};}
    if(path.startsWith('/api/annotations?'))return {video,annotations:structuredClone(stored),movements:structuredClone(catalog)};
    if(path==='/api/annotations'||path==='/api/annotations/update'){
      const item={...body,id:body.id||'new-record',revision:(body.revision||0)+1,movement_color:catalog.find(m=>m.id===body.movement_id).color};stored=stored.filter(r=>r.id!==item.id);stored.push(item);return {annotation:item};
    }
    throw new Error('Unexpected request: '+path);
  }});
  await controller.selectVideo('v1');await settle();
  return {...f,controller,calls,toasts,stored:()=>stored};
}
async function draw(f,start=1,end=3){
  const root=f.root||f.get('annotation-timeline'),lane=root.querySelector('.atl-lane');assert.ok(lane,'shared selection lane missing');
  await root.emit('pointerdown',{target:lane,clientX:100+start*50});
  await root.emit('pointermove',{target:lane,clientX:100+end*50});
  await root.emit('pointerup',{target:lane,clientX:100+end*50});await settle();
}

test('three movements share exactly one selection bar; existing intervals keep every color and identity',async t=>{
  const f=timelineFixture(t),original=JSON.stringify(f.data.records);
  assert.equal(f.root.querySelectorAll('.atl-lane').length,1);
  assert.equal(f.root.querySelectorAll('.atl-movement-label').length,0);
  const bars=f.root.querySelectorAll('.atl-record');assert.equal(bars.length,3);
  assert.deepEqual(bars.map(bar=>bar.dataset.record).sort(),['r1','r2','r3']);
  for(const record of records){const bar=bars.find(bar=>bar.dataset.record===record.id);assert.equal(bar.style['--movement-color'],record.movement_color);assert.match(bar.getAttribute('aria-label'),new RegExp(record.label));}
  assert.equal(JSON.stringify(f.data.records),original);
  await bars.find(bar=>bar.dataset.record==='r2').click();await settle();assert.equal(f.selected[0].id,'r2');
});
test('shared bar supports forward and reverse drags without saving or changing existing records',async t=>{
  const f=timelineFixture(t);await draw(f,1,3);assert.deepEqual(f.drafts.at(-1),{start_sec:1,end_sec:3,movement_id:'m1',id:null});
  await draw(f,3,1);assert.deepEqual(f.drafts.at(-1),{start_sec:1,end_sec:3,movement_id:'m1',id:null});assert.equal(f.data.records.length,3);
});
test('interval selection is possible before any movement has been chosen',async t=>{
  const f=timelineFixture(t,{activeMovementId:null,movements:[],records:[]});await draw(f,2,4);
  assert.equal(f.drafts.length,1);assert.equal(f.drafts[0].movement_id,null);
  assert.equal(f.root.querySelectorAll('.atl-selection').length,1);assert.equal(f.root.querySelectorAll('.atl-handle').length,2);
});
test('moving one boundary by keyboard retains the saved interval identity and other exact boundary',async t=>{
  const selection={...records[0]},f=timelineFixture(t,{selection,activeMovementId:'m1'});
  const handle=f.root.querySelectorAll('.atl-handle').find(item=>item.dataset.edge==='end');await handle.emit('keydown',key('ArrowRight'));await settle();
  assert.equal(f.drafts.length,1);assert.equal(f.drafts[0].id,'r1');assert.equal(f.drafts[0].start_sec,1.125);assert.ok(f.drafts[0].end_sec>3.578);
});
test('cancelled pointer gesture leaves the canonical selection intact',async t=>{
  const selection={movement_id:'m1',start_sec:1,end_sec:3,id:null},f=timelineFixture(t,{selection});
  const lane=f.root.querySelector('.atl-lane');await f.root.emit('pointerdown',{target:lane,clientX:350});await f.root.emit('pointermove',{target:lane,clientX:450});await f.root.emit('pointercancel',{target:lane,clientX:450});await settle();
  assert.equal(f.drafts.length,0);assert.deepEqual(f.data.selection,selection);assert.equal(f.root.querySelectorAll('.atl-selection').length,1);
});
test('choosing a movement after drawing retains the range and notes, then saves that selected movement',async t=>{
  const f=await controllerFixture(t);assert.equal(f.get('annotation-save').disabled,true);await draw(f,1,3);assert.equal(f.get('annotation-save').disabled,true);assert.equal(f.get('annotation-timeline').querySelector('.atl-selection').dataset.movement,'');f.get('annotation-notes').value='Bebeğin gövdesi yerde';
  await selectButton(f,'m2').click();await settle();assert.equal(f.get('annotation-confirm-dialog').open,false);
  assert.equal(f.get('annotation-start').value,'1');assert.equal(f.get('annotation-end').value,'3');assert.equal(f.get('annotation-notes').value,'Bebeğin gövdesi yerde');
  assert.equal(f.get('annotation-selected-movement').textContent,'Hareket 2');assert.equal(f.get('annotation-save').disabled,false);
  assert.equal(f.calls.some(call=>call.body!==undefined),false);
  await f.get('annotation-form').emit('submit');await settle();const save=f.calls.find(call=>call.path==='/api/annotations');
  assert.equal(save.body.movement_id,'m2');assert.equal(save.body.start_sec,1);assert.equal(save.body.end_sec,3);assert.equal(save.body.notes,'Bebeğin gövdesi yerde');
  assert.equal(f.get('annotation-start').value,'');assert.equal(f.get('annotation-end').value,'');assert.equal(f.get('annotation-notes').value,'');
  assert.equal(f.get('annotation-timeline').querySelectorAll('.atl-selection').length,0);assert.equal(f.get('annotation-timeline').querySelectorAll('.atl-record').length,1);assert.equal(f.get('annotation-save').disabled,true);
});
test('relabelling an existing interval updates that record with its revision and exact original times',async t=>{
  const f=await controllerFixture(t,[records[0]]),bar=f.get('annotation-timeline').querySelector('.atl-record');await bar.click();await settle();
  await selectButton(f,'m3').click();await settle();assert.equal(f.get('annotation-confirm-dialog').open,false);
  assert.equal(f.get('annotation-start').value,'1.125');assert.equal(f.get('annotation-end').value,'3.578');assert.equal(f.get('annotation-notes').value,'Özgün kayıt');
  await f.get('annotation-form').emit('submit');await settle();const save=f.calls.find(call=>call.path==='/api/annotations/update');
  assert.ok(save);assert.equal(save.body.id,'r1');assert.equal(save.body.revision,2);assert.equal(save.body.movement_id,'m3');assert.equal(save.body.start_sec,1.125);assert.equal(save.body.end_sec,3.578);
});

test('adding a new movement retains the selected record and unsaved notes for the subsequent update',async t=>{
  const f=await controllerFixture(t,[records[0]]);await f.get('annotation-timeline').querySelector('.atl-record').click();await settle();
  f.get('annotation-notes').value='Yeni hareket seçilirken bu not kalmalı';
  await f.get('annotation-add-movement').click();await settle();
  assert.equal(f.get('annotation-confirm-dialog').open,false);assert.equal(f.get('annotation-selected-movement').textContent,'Hareket 4');
  assert.equal(f.get('annotation-start').value,'1.125');assert.equal(f.get('annotation-end').value,'3.578');assert.equal(f.get('annotation-notes').value,'Yeni hareket seçilirken bu not kalmalı');
  assert.equal(f.get('annotation-timeline').querySelectorAll('.atl-lane').length,1);assert.equal(f.get('annotation-timeline').querySelector('.atl-selection').style['--movement-color'],'#bb7733');
  assert.equal(f.calls.some(call=>call.path==='/api/annotations/update'),false);
  await f.get('annotation-form').emit('submit');await settle();const save=f.calls.find(call=>call.path==='/api/annotations/update');
  assert.ok(save);assert.equal(save.body.id,'r1');assert.equal(save.body.revision,2);assert.equal(save.body.movement_id,'m4');assert.equal(save.body.start_sec,1.125);assert.equal(save.body.end_sec,3.578);assert.equal(save.body.notes,'Yeni hareket seçilirken bu not kalmalı');
});

test('keyboard can create an unassigned interval and changing its label updates only the draft color',async t=>{
  const f=timelineFixture(t,{activeMovementId:null,currentTime:2});const lane=f.root.querySelector('.atl-lane');await lane.emit('keydown',key('Enter'));await settle();
  assert.equal(f.drafts.length,1);assert.equal(f.drafts[0].movement_id,null);assert.ok(Math.abs(f.drafts[0].start_sec-2)<1e-9);
  const original={...f.data.selection};f.data.activeMovementId='m3';f.data.selection={...original,movement_id:'m3'};f.timeline.setData(f.data);
  assert.equal(f.root.querySelector('.atl-selection').style['--movement-color'],'#227755');assert.equal(f.data.selection.start_sec,original.start_sec);assert.equal(f.data.selection.end_sec,original.end_sec);
});
test('pointer resize preserves the other boundary and saved identity',async t=>{
  const f=timelineFixture(t,{selection:{...records[0]}}),handle=f.root.querySelectorAll('.atl-handle').find(item=>item.dataset.edge==='end');
  await f.root.emit('pointerdown',{target:handle,clientX:279});await f.root.emit('pointermove',{target:handle,clientX:350});await f.root.emit('pointerup',{target:handle,clientX:350});await settle();
  assert.equal(f.drafts.length,1);assert.equal(f.drafts[0].id,'r1');assert.equal(f.drafts[0].start_sec,1.125);assert.equal(f.drafts[0].end_sec,5);
});
test('zoom retains one shared bar and leaves source interval times unchanged',async t=>{
  const f=timelineFixture(t,{selection:{...records[0]}}),original=JSON.stringify(f.data.records),width=f.root.querySelector('.atl-canvas').style.width;
  await f.root.querySelectorAll('button').find(button=>button.getAttribute('aria-label')==='Zaman çizelgesini yakınlaştır').click();
  assert.notEqual(f.root.querySelector('.atl-canvas').style.width,width);assert.equal(f.root.querySelectorAll('.atl-lane').length,1);assert.equal(JSON.stringify(f.data.records),original);assert.equal(f.data.selection.start_sec,1.125);assert.equal(f.data.selection.end_sec,3.578);
});
