/** Native madmom canonical-PCM frontend. Reads: spectral.js and verified DSP assets. */
import {fft} from './spectral.js';
const f=Math.fround;
export function spectrum(audio,asset){
 const n=asset.n_fft,hop=44100/asset.fps,frames=Math.ceil(audio.length/hop),bands=asset.filters.length;
 const out=new Float32Array(frames*bands),frame=new Float64Array(n),mags=new Float32Array(n/2);
 for(let t=0;t<frames;t++){
  const offset=Math.trunc(t*hop)-n/2;
  for(let i=0;i<n;i++){const k=offset+i;frame[i]=(k>=0&&k<audio.length?audio[k]:0)*asset.window[i];}
  const {real,imag}=fft(frame);
  for(let k=0;k<n/2;k++)mags[k]=Math.hypot(real[k],imag[k]);
  for(let b=0;b<bands;b++){
   let sum=0;for(const [k,w]of asset.filters[b])sum+=mags[k]*w;
   const val=f(f(sum)+asset.add);
   out[t*bands+b]=asset.log==='ln'?Math.log(val):Math.log10(val);
  }
 }
 return {data:out,shape:[frames,bands]};
}
export function onsetFrontend(audio,assets){
 const branches=assets.map(a=>spectrum(audio,a)),frames=branches[0].shape[0],data=new Float32Array(frames*80*3);
 for(let t=0;t<frames;t++)for(let b=0;b<80;b++)for(let c=0;c<3;c++)data[(t*80+b)*3+c]=branches[c].data[t*80+b];
 return {data,shape:[frames,80,3]};
}
