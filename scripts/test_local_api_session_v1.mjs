// Exercise the actual app API wrapper without a DOM, server or model run.
import assert from 'node:assert/strict';
import { readFile } from 'node:fs/promises';
import test from 'node:test';

const source=await readFile(new URL('../app/pose_comparison_v1/app.js',import.meta.url),'utf8');
const start=source.indexOf('// Local session recovery:');
const end=source.indexOf('// End local session recovery.',start);
assert.ok(start>=0&&end>start);
const factory=new Function('state','fetch',source.slice(start,end)+'\nreturn api;');
const reply=(status,data)=>({status,ok:status>=200&&status<300,json:async()=>data});
const expired=()=>reply(403,{code:'SESSION_EXPIRED',error:'Yerel oturumun süresi doldu.'});
function fixture(handler){
  const state={token:'old-session'},calls=[];
  const api=factory(state,async(path,options={})=>{
    calls.push({path,options});return handler(path,options,calls.length);
  });
  return {state,calls,api};
}

test('successful POST sends one request with the current token and exact JSON body',async()=>{
  const f=fixture(()=>reply(200,{saved:true}));
  assert.deepEqual(await f.api('/api/annotations',{note:'sağa dönüş'}),{saved:true});
  assert.equal(f.calls.length,1);
  assert.equal(f.calls[0].options.headers['X-Pose-Token'],'old-session');
  assert.equal(f.calls[0].options.body,'{"note":"sağa dönüş"}');
});

test('an explicit stale POST session refreshes the token and retries exactly once',async()=>{
  const f=fixture((path,options,index)=>{
    if(path==='/api/bootstrap')return reply(200,{token:'new-session'});
    return index===1?expired():reply(200,{saved:true});
  });
  await f.api('/api/annotations',{start:1,end:2});
  assert.deepEqual(f.calls.map(x=>x.path),['/api/annotations','/api/bootstrap','/api/annotations']);
  assert.equal(f.calls[0].options.headers['X-Pose-Token'],'old-session');
  assert.equal(f.calls[2].options.headers['X-Pose-Token'],'new-session');
  assert.equal(f.calls[0].options.body,f.calls[2].options.body);
  assert.equal(f.state.token,'new-session');
});

test('a second expiry is reported without an infinite replay',async()=>{
  const f=fixture(path=>path==='/api/bootstrap'?reply(200,{token:'new-session'}):expired());
  await assert.rejects(f.api('/api/queue',{}),{status:403,code:'SESSION_EXPIRED'});
  assert.equal(f.calls.length,3);
});

for(const [status,code] of [[403,'LOCAL_ORIGIN_REQUIRED'],[403,undefined],[400,'SESSION_EXPIRED'],[500,'SESSION_EXPIRED'],[500,'SERVER_ERROR']]){
  test(`${status} ${code||'ordinary refusal'} never triggers a retry or token refresh`,async()=>{
    const f=fixture(()=>reply(status,{error:'Refused',...(code?{code}:{})}));
    await assert.rejects(f.api('/api/queue',{}),{status});
    assert.equal(f.calls.length,1);
  });
}

test('a network error never replays a possibly completed mutation',async()=>{
  const problem=new Error('Network interrupted');const f=fixture(()=>{throw problem;});
  await assert.rejects(f.api('/api/annotations',{}),problem);
  assert.equal(f.calls.length,1);
});

test('GET requests do not carry a token or initiate recovery on a 403',async()=>{
  const f=fixture(()=>expired());
  await assert.rejects(f.api('/api/jobs'),{status:403,code:'SESSION_EXPIRED'});
  assert.equal(f.calls.length,1);assert.deepEqual(f.calls[0].options,{});
});

test('failed bootstrap leaves the old token and does not resend the POST',async()=>{
  const f=fixture(path=>path==='/api/bootstrap'?reply(403,{code:'LOCAL_ORIGIN_REQUIRED',error:'Wrong origin'}):expired());
  await assert.rejects(f.api('/api/queue',{}),{status:403,code:'LOCAL_ORIGIN_REQUIRED'});
  assert.deepEqual(f.calls.map(x=>x.path),['/api/queue','/api/bootstrap']);
  assert.equal(f.state.token,'old-session');
});

test('invalid bootstrap token does not overwrite the old session or replay',async()=>{
  for(const token of ['',null,42,undefined]){
    const f=fixture(path=>path==='/api/bootstrap'?reply(200,{token}):expired());
    await assert.rejects(f.api('/api/queue',{}),/Yerel oturum yenilenemedi/);
    assert.equal(f.calls.length,2);assert.equal(f.state.token,'old-session');
  }
});

test('simultaneous expired POSTs share one bootstrap request',async()=>{
  let release,bootstraps=0;
  const f=fixture((path,options)=>{
    if(path==='/api/bootstrap'){
      bootstraps++;
      return new Promise(resolve=>{release=()=>resolve(reply(200,{token:'new-session'}));});
    }
    return options.headers['X-Pose-Token']==='old-session'?expired():reply(200,{saved:true});
  });
  const first=f.api('/api/annotations',{id:1});
  const second=f.api('/api/annotations',{id:2});
  // Both failures must reach their shared bootstrap before it is released.
  for(let n=0;n<6;n++)await Promise.resolve();
  assert.equal(bootstraps,1);release();
  assert.deepEqual(await Promise.all([first,second]),[{saved:true},{saved:true}]);
  assert.equal(f.calls.filter(x=>x.path==='/api/bootstrap').length,1);
  assert.equal(f.calls.filter(x=>x.path==='/api/annotations').length,4);
});

test('a late old-session failure reuses the token already refreshed by another POST',async()=>{
  let releaseLate;
  const f=fixture((path,options)=>{
    if(path==='/api/bootstrap')return reply(200,{token:'new-session'});
    if(path==='/api/late'&&options.headers['X-Pose-Token']==='old-session')return new Promise(resolve=>{releaseLate=()=>resolve(expired());});
    return options.headers['X-Pose-Token']==='old-session'?expired():reply(200,{saved:true});
  });
  const late=f.api('/api/late',{});await f.api('/api/early',{});releaseLate();await late;
  assert.equal(f.calls.filter(x=>x.path==='/api/bootstrap').length,1);
});
