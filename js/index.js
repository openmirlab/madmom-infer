/** Reusable native madmom browser entry with verified, lazy task-local assets.
 * The host supplies canonical PCM and ORT; this package owns DSP and decoding.
 * Reads: models.js, shared frontend/FFT, chords.js and downbeats.js.
 */
import {MODELS, PUBLICATION} from './models.js';
import {spectrum,onsetFrontend} from './frontend.js';
import {chordFrontend,decodeChords} from './chords.js';
import {downbeatFrontend,decodeDownbeats} from './downbeats.js';
export {MODELS,PUBLICATION};

const ROOTS=['A','A#','B','C','C#','D','D#','E','F','F#','G','G#'];
const SAMPLE_RATE=44100;
const MINIMUM_SAMPLES=6*SAMPLE_RATE;
export const KEY_LABELS=Object.freeze(['A major','Bb major','B major','C major','Db major','D major','Eb major','E major','F major','F# major','G major','Ab major','A minor','Bb minor','B minor','C minor','C# minor','D minor','D# minor','E minor','F minor','F# minor','G minor','G# minor']);
export const TASKS=Object.freeze(['key','onsets','chords','downbeats']);
const FILES={key:['key.onnx','cnn-frontend.json'],onsets:['onset.onnx','cnn-frontend.json'],
  chords:['deep-chroma.onnx','chords-frontend.json','crf-layout.json','crf-weights.f32'],
  downbeats:['downbeats.onnx','downbeats-frontend.json','dbn-config.json']};
const OUTPUT={key:'probs',onsets:'activations',chords:'chroma',downbeats:'activations'};
const abort=signal=>{if(signal?.aborted)throw new DOMException('Analysis aborted','AbortError');};
const argmax=a=>{let k=0;for(let i=1;i<a.length;i++)if(a[i]>a[k])k=i;return k;};
const eventTimes=a=>{const result=[];let previous=-Infinity;for(let i=0;i<a.length;i++)if(a[i]>=.5){const t=i/100;if(t-previous>.03+1e-12){result.push(t);previous=t;}}return result;};

/** Native result meaning is available without downloading/loading model files. */
export function getTaskMetadata(task) {
  if(!TASKS.includes(task))throw new RangeError('Unsupported madmom task');
  return Object.freeze({task,sampleRate:SAMPLE_RATE,channels:1,dtype:'float32',minimumSamples:MINIMUM_SAMPLES,
    frameRate:{key:5,onsets:100,chords:10,downbeats:100}[task],clock:'input-relative seconds',
    frameAnchor:'center; first frame at zero; native padded tail retained',
    weightsLicense:'CC-BY-NC-SA-4.0',scoreMeaning:task==='key'?'whole-input softmax':task==='chords'?'12 independent chroma activations; no final chord confidence':'native frame activations; not calibrated confidence',
    vocabulary:task==='key'?KEY_LABELS:task==='chords'?[...ROOTS.map(x=>x+':maj'),...ROOTS.map(x=>x+':min'),'N']:null});
}

/** Create one task instance; sessions are lazy/reused and dispose permits reload.
 * Abort is checked around synchronous DSP/decoder and awaited ORT work. It does
 * not interrupt an executing FFT, Viterbi/DBN recurrence or ORT session.run call.
 */
export function createMadmom({ort,task='chords',assets=MODELS[task],fetch:fetchAsset=globalThis.fetch,
  executionProviders=['wasm'],onProgress}={}) {
  getTaskMetadata(task);
  if(!ort?.InferenceSession?.create||!ort?.Tensor)throw new TypeError('A caller-provided ONNX Runtime instance is required');
  if(typeof fetchAsset!=='function')throw new TypeError('A fetch implementation is required');
  if(!Array.isArray(executionProviders)||executionProviders.length===0)throw new TypeError('executionProviders must be nonempty');
  if(!assets||FILES[task].some(name=>!assets[name]||typeof assets[name].url!=='string'||!/^([0-9a-f]{64})$/i.test(assets[name].sha256)))
    throw new TypeError('Each required asset needs an explicit URL and SHA-256; published defaults may not yet be configured');
  const descriptors=Object.fromEntries(FILES[task].map(name=>[name,{...assets[name]}]));
  let session=null,loaded=null,busy=false;
  async function verified(name,signal) {
    abort(signal);
    const response=await fetchAsset(descriptors[name].url,{signal});
    if(!response.ok)throw new Error(`madmom asset ${name}: HTTP ${response.status}`);
    const bytes=await response.arrayBuffer();abort(signal);
    if(!globalThis.crypto?.subtle)throw new Error('SHA256 requires Web Crypto (HTTPS or localhost)');
    const actual=[...new Uint8Array(await crypto.subtle.digest('SHA-256',bytes))].map(x=>x.toString(16).padStart(2,'0')).join('');
    if(actual!==descriptors[name].sha256.toLowerCase())throw new Error(`madmom SHA256 mismatch: ${name}`);
    return bytes;
  }
  async function load(signal,progress) {
    progress?.({stage:'download',fraction:0});
    const values={};
    for(const name of FILES[task])values[name]=await verified(name,signal);
    const model=values[FILES[task][0]];
    const data={};
    for(const name of FILES[task].slice(1))data[name]=name.endsWith('.f32')?new Float32Array(values[name]):JSON.parse(new TextDecoder().decode(values[name]));
    abort(signal);
    let created;
    try {
      created=await ort.InferenceSession.create(new Uint8Array(model),{executionProviders});abort(signal);
      if(created.inputNames.length!==1||created.inputNames[0]!=='features'||created.outputNames.length!==1||created.outputNames[0]!==OUTPUT[task])throw new Error('madmom tensor contract mismatch');
      progress?.({stage:'download',fraction:1});
      loaded=data;session=created;
    } catch(error) {if(created)await created.release();throw error;}
  }
  return {
    metadata:getTaskMetadata(task),
    async analyze(audio,{signal,onProgress:progress=onProgress}={}) {
      if(busy)throw new Error('madmom is busy; serialize analyze and dispose calls');
      if(!(audio instanceof Float32Array)||audio.length<MINIMUM_SAMPLES)throw new TypeError('Expected at least six seconds of mono float32 PCM at 44100 Hz');
      for(const x of audio)if(!Number.isFinite(x))throw new TypeError('PCM must be finite');
      busy=true;let input,outputs;
      try {
        abort(signal);if(!session)await load(signal,progress);abort(signal);
        progress?.({stage:'frontend',fraction:0});
        const features=task==='key'?spectrum(audio,loaded['cnn-frontend.json'].key):task==='onsets'?onsetFrontend(audio,loaded['cnn-frontend.json'].onset):task==='chords'?chordFrontend(audio,loaded['chords-frontend.json']):downbeatFrontend(audio,loaded['downbeats-frontend.json']);
        const shape=features.shape??[features.frames,task==='chords'?1575:314];
        abort(signal);progress?.({stage:'inference',fraction:0});
        input=new ort.Tensor('float32',features.data,shape);
        outputs=await session.run({features:input});abort(signal);
        const tensor=outputs[OUTPUT[task]],data=tensor?.data,frames=shape[0];
        const expected=task==='key'?24:task==='chords'?frames*12:task==='downbeats'?frames*2:frames;
        const dimensions=task==='key'?[1,24]:task==='chords'?[frames,12]:task==='downbeats'?[frames,2]:[frames];
        if(tensor?.type!=='float32'||!(data instanceof Float32Array)||data.length!==expected||
          tensor.dims?.length!==dimensions.length||dimensions.some((n,i)=>tensor.dims[i]!==n))throw new Error('madmom output contract mismatch');
        for(const x of data)if(!Number.isFinite(x))throw new Error('madmom output is nonfinite');
        const values=new Float32Array(data);progress?.({stage:'decode',fraction:0});
        let result;
        if(task==='key'){const keyIndex=argmax(values);result={task,key:KEY_LABELS[keyIndex],keyIndex,probabilities:values};}
        else if(task==='onsets')result={task,onsets:eventTimes(values),activations:values,frameRate:100};
        else if(task==='chords')result={task,chords:decodeChords(values,frames,loaded['crf-weights.f32'],loaded['crf-layout.json']),chroma:values,frameRate:10};
        else result={task,...decodeDownbeats(values,loaded['dbn-config.json'].intervals),activations:values,frameRate:100};
        abort(signal);progress?.({stage:'complete',fraction:1});return result;
      } finally {
        for(const tensor of Object.values(outputs??{}))tensor?.dispose?.();input?.dispose?.();busy=false;
      }
    },
    async dispose(){
      if(busy)throw new Error('madmom is busy; serialize analyze and dispose calls');
      busy=true;
      try{const old=session;session=null;loaded=null;if(old)await old.release();}finally{busy=false;}
    },
  };
}
