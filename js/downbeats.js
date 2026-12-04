/** Native 100-fps downbeat features and DBN dispatch. Reads: shared FFT, dbn.js and verified DSP assets. */
import {fft} from "./spectral.js";
import {dbnFromProbabilities} from "./dbn.js";
const f=Math.fround;
export function downbeatFrontend(pcm,assets){
 const frames=Math.ceil(pcm.length/441),width=314,out=new Float32Array(frames*width);let col=0;
 for(const a of assets){
  const frame=new Float64Array(a.n),bands=a.filters.length,spec=new Float32Array(frames*bands),mag=new Float32Array(a.n/2);
  for(let t=0;t<frames;t++){
   const start=t*441-a.n/2;
   for(let i=0;i<a.n;i++){const j=start+i;frame[i]=(j>=0&&j<pcm.length?pcm[j]:0)*a.window[i];}
   const {real,imag}=fft(frame);
   for(let k=0;k<mag.length;k++)mag[k]=Math.hypot(real[k],imag[k]);
   for(let b=0;b<bands;b++){let sum=0;for(const [k,w] of a.filters[b])sum+=mag[k]*w;spec[t*bands+b]=Math.log10(f(f(sum)+1));}
  }
  for(let t=0;t<frames;t++)for(let b=0;b<bands;b++){
   const s=spec[t*bands+b];out[t*width+col+b]=s;
   out[t*width+col+bands+b]=t<a.diff_frames?0:Math.max(0,f(s-spec[(t-a.diff_frames)*bands+b]));
  }
  col+=bands*2;
 }
 return {data:out,frames};
}
export function decodeDownbeats(acts, intervals){const n=acts.length/2,b=new Float32Array(n),d=new Float32Array(n);for(let i=0;i<n;i++){b[i]=acts[2*i];d[i]=acts[2*i+1];}return dbnFromProbabilities(b,d,intervals);}
