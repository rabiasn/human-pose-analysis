// Historical image data stays local; exercise the actual UI without loading it.
import assert from 'node:assert/strict';
import {readFile} from 'node:fs/promises';
import test from 'node:test';

const source=await readFile(new URL('../app/pose_comparison_v1/app.js',import.meta.url),'utf8');
function functionSource(start,end){
  const a=source.indexOf(start),b=source.indexOf(end,a);
  assert.ok(a>=0&&b>a,'The tested application functions must be present.');
  return source.slice(a,b);
}
const restoreSource=functionSource('function restoreWorkspace(saved){','async function loadResult(');
const renderSource=functionSource('function renderVideos(){','function renderQueueCount(){');

function workspace(pilotAvailable,overrides={}){
  const state={videos:[],jobs:[],pilotAvailable,selected:new Set(),focus:null,...overrides};
  const fields=new Map();
  const field=id=>{
    if(!fields.has(id))fields.set(id,{});
    return fields.get(id);
  };
  const restore=new Function('state','$','document',restoreSource+'\nreturn restoreWorkspace;')(
    state,field,{querySelectorAll:()=>[]});
  return {state,restore};
}

function history(pilotAvailable,annotationActive=false){
  const state={pilotAvailable,videos:[],focus:null},created=[],synced=[];
  const container={scrollTop:0,children:[],replaceChildren(){this.children=[];},
    append(element){this.children.push(element);}};
  const document={createElement(tag){
    const element={tag,events:new Map(),addEventListener(name,handler){this.events.set(name,handler);}};
    created.push(element);return element;
  }};
  const annotations={isActive:()=>annotationActive,syncVideos:(...args)=>synced.push(args)};
  const render=new Function('state','$','document','annotations','saveWorkspace','renderQueueCount',
    renderSource+'\nreturn renderVideos;')(state,()=>container,document,annotations,()=>{},()=>{});
  return {state,container,created,synced,render};
}

test('a saved pilot cannot reopen when its private local files are unavailable',()=>{
  const empty=workspace(false);
  assert.equal(empty.restore({resultId:'pilot',focus:null}),null);
  assert.equal(empty.state.focus,null);
  const availableRun=workspace(false,{
    videos:[{video_id:'clip-a'}],
    jobs:[{id:'run-a',video_id:'clip-a',result_path:'saved-result.json'}],
  });
  assert.equal(availableRun.restore({resultId:'pilot',focus:null}),'run-a');
  assert.equal(availableRun.state.focus,'clip-a');
});

test('a saved pilot still opens when its local files are available',()=>{
  const f=workspace(true);
  assert.equal(f.restore({resultId:'pilot',focus:null}),'pilot');
  assert.equal(f.state.focus,null);
  assert.equal(f.state.persistenceReady,true);
});

test('the unavailable pilot has no history button in either workflow',()=>{
  for(const annotationActive of [false,true]){
    const f=history(false,annotationActive);f.render();
    assert.deepEqual(f.created,[]);
    assert.deepEqual(f.container.children,[]);
    assert.deepEqual(f.synced,[[[],null]]);
  }
});

test('an available pilot keeps its comparison button and hides it during annotation',()=>{
  for(const annotationActive of [false,true]){
    const f=history(true,annotationActive);f.render();
    assert.equal(f.container.children.length,1);
    const button=f.container.children[0];
    assert.equal(button.tag,'button');
    assert.equal(button.className,'history-item');
    assert.equal(button.textContent,'Önceki 10 resimlik çalışma');
    assert.equal(button.hidden,annotationActive);
    assert.equal(typeof button.events.get('click'),'function');
  }
});
