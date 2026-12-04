/** Public factory contract and failure/lifecycle checks with counted I/O/model work. */
import test from 'node:test';
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {createMadmom,getTaskMetadata,KEY_LABELS} from '../index.js';

const pcm=new Float32Array(6*44100);
function setup({failDownload=false,badHash=false,badShape=false,afterCreate=null,run=null}={}) {
  const model=new Uint8Array([1,2,3]);
  const json=new TextEncoder().encode(JSON.stringify({key:{n_fft:2,fps:5,window:[1,1],filters:[[[0,1]]],log:'log10',add:1}}));
  const data={'key.onnx':model,'cnn-frontend.json':json};
  const counts={fetch:0,create:0,run:0,release:0,dispose:0};
  const assets=Object.fromEntries(Object.entries(data).map(([name,bytes])=>[name,{url:name,sha256:badHash?'0'.repeat(64):createHash('sha256').update(bytes).digest('hex')}]));
  class Tensor {
    constructor(type,data,dims){Object.assign(this,{type,data,dims});}
    dispose(){counts.dispose++;}
  }
  const ort={Tensor,InferenceSession:{async create(){counts.create++;afterCreate?.();return {
    inputNames:['features'],outputNames:['probs'],async run(){counts.run++;if(run)await run();const values=new Float32Array(24);values[1]=1;return {probs:new Tensor('float32',values,badShape?[2,12]:[1,24])};},async release(){counts.release++;},
  };}}};
  let fail=failDownload;
  async function fetch(url){counts.fetch++;if(fail){fail=false;return {ok:false,status:503};}const bytes=data[url];return {ok:true,status:200,async arrayBuffer(){return bytes.slice().buffer;}};}
  return {counts,assets,ort,fetch,entry:createMadmom({ort,task:'key',assets,fetch})};
}
test('native metadata exposes actual enharmonic labels and separate chord vocabulary',()=>{
  assert.equal(KEY_LABELS[1],'Bb major');assert.equal(KEY_LABELS[4],'Db major');assert.equal(KEY_LABELS[12],'A minor');
  assert.equal(getTaskMetadata('chords').vocabulary[1],'A#:maj');assert.equal(getTaskMetadata('chords').vocabulary[24],'N');
  assert.equal(getTaskMetadata('chords').frameRate,10);
});
test('invalid task/config and PCM fail before expensive model work',async()=>{
  assert.throws(()=>createMadmom({task:'other'}),/Unsupported/);
  const x=setup();for(const input of [[],new Float32Array(0),new Float32Array(1)])await assert.rejects(x.entry.analyze(input),/six seconds/);
  const invalid=pcm.slice();invalid[100]=NaN;await assert.rejects(x.entry.analyze(invalid),/finite/);
  assert.deepEqual(x.counts,{fetch:0,create:0,run:0,release:0,dispose:0});
});
test('pre-aborted input performs no fetch or model work',async()=>{
  const x=setup(),controller=new AbortController();controller.abort();
  await assert.rejects(x.entry.analyze(pcm,{signal:controller.signal}),{name:'AbortError'});assert.equal(x.counts.fetch,0);
});
test('download failure permits retry and repeated calls reuse the session',async()=>{
  const x=setup({failDownload:true});await assert.rejects(x.entry.analyze(pcm),/503/);
  const first=await x.entry.analyze(pcm);const second=await x.entry.analyze(pcm);
  assert.equal(first.key,'Bb major');assert.equal(second.key,'Bb major');assert.equal(x.counts.create,1);assert.equal(x.counts.run,2);
  assert.notEqual(first.probabilities,second.probabilities);assert.equal(x.counts.dispose,4);
  await x.entry.dispose();await x.entry.dispose();assert.equal(x.counts.release,1);
  await x.entry.analyze(pcm);assert.equal(x.counts.create,2);await x.entry.dispose();
});
test('asset corruption rejects before session construction',async()=>{
  const x=setup({badHash:true});await assert.rejects(x.entry.analyze(pcm),/SHA256/);assert.equal(x.counts.create,0);
});
test('post-construction abort releases the unaccepted session',async()=>{
  const controller=new AbortController(),x=setup({afterCreate:()=>controller.abort()});
  await assert.rejects(x.entry.analyze(pcm,{signal:controller.signal}),{name:'AbortError'});assert.equal(x.counts.release,1);assert.equal(x.counts.run,0);
});
test('malformed output shape is rejected and tensors are disposed',async()=>{
  const x=setup({badShape:true});await assert.rejects(x.entry.analyze(pcm),/output contract/);assert.equal(x.counts.dispose,2);await x.entry.dispose();
});
test('overlapping analyze/dispose rejects while an awaited inference is active',async()=>{
  let release,entered;const ready=new Promise(r=>entered=r),waiting=new Promise(r=>release=r);
  const x=setup({run:()=>{entered();return waiting;}});const running=x.entry.analyze(pcm);await ready;
  await assert.rejects(x.entry.analyze(pcm),/busy/);await assert.rejects(x.entry.dispose(),/busy/);
  release();await running;await x.entry.dispose();
});
