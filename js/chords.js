/** DeepChroma context and native float32 CRF decoder. Reads: shared FFT and verified DSP/CRF assets. */
import {fft} from "./spectral.js";
const f=Math.fround;
export function chordFrontend(audio,a){
 const count=Math.ceil(audio.length/a.hop),bins=a.bins,logspec=new Float32Array(count*bins),frame=new Float64Array(a.frame_size),mag=new Float32Array(a.frame_size/2);
 for(let t=0;t<count;t++){
  const start=t*a.hop-a.frame_size/2;
  for(let i=0;i<a.frame_size;i++){const j=start+i;frame[i]=(j<0||j>=audio.length?0:audio[j])*a.window[i];}
  const {real,imag}=fft(frame);
  for(let k=0;k<mag.length;k++)mag[k]=Math.sqrt(real[k]*real[k]+imag[k]*imag[k]);
  for(let b=0;b<bins;b++){let v=0;for(const[k,w]of a.filterbank[b])v+=mag[k]*w;logspec[t*bins+b]=Math.log10(f(f(v)+1));}
 }
 const out=new Float32Array(count*15*bins);
 for(let t=0;t<count;t++)for(let j=0;j<15;j++){const source=t+j-7;if(source>=0&&source<count)out.set(logspec.subarray(source*bins,(source+1)*bins),(t*15+j)*bins);}
 return {data:out,frames:count};
}
export function decodeChords(chroma,n,weights,layout){
 const get=k=>weights.subarray(layout[k].offset,layout[k].offset+layout[k].count),A=get('A'),W=get('W'),bias=get('c'),pi=get('pi'),tau=get('tau'),ns=25,bt=new Uint32Array(n*ns),targets=new Uint32Array(n);
 let prev=Float32Array.from(pi),next=new Float32Array(ns);
 for(let t=0;t<n;t++){
  for(let j=0;j<ns;j++){
   let best=-Infinity,arg=0;for(let i=0;i<ns;i++){const v=f(A[i*ns+j]+prev[i]);if(v>best){best=v;arg=i;}}
   let obs=0;for(let i=0;i<12;i++)obs+=chroma[t*12+i]*W[i*ns+j];
   next[j]=f(f(bias[j]+f(obs))+best);bt[t*ns+j]=arg;
  }
  [prev,next]=[next,prev];
 }
 let best=0;for(let j=1;j<ns;j++)if(f(prev[j]+tau[j])>f(prev[best]+tau[best]))best=j;
 targets[n-1]=best;for(let t=n-2;t>=0;t--)targets[t]=bt[(t+1)*ns+targets[t+1]];
 const names=['A','A#','B','C','C#','D','D#','E','F','F#','G','G#'];
 const label=id=>id===24?'N':names[id%12]+(id<12?':maj':':min');
 const result=[];let start=0;for(let t=0;t<n;t++)if(t+1===n||targets[t+1]!==targets[t]){result.push({start:start*0.1,end:t+1===n?(n-1)*0.1+0.1:(t+1)*0.1,label:label(targets[t])});start=t+1;}
 return result;
}
