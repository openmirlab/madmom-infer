export type MadmomTask = 'key' | 'onsets' | 'chords' | 'downbeats';
export interface Asset {url: string; sha256: string}
export interface Progress {stage: 'download'|'frontend'|'inference'|'decode'|'complete'; fraction:number}
export interface TensorLike {readonly type:string; readonly data:unknown; readonly dims:readonly number[]; dispose?():void}
export interface OrtLike {
  Tensor:new(type:'float32',data:Float32Array,dims:number[])=>TensorLike;
  InferenceSession:{create(data:Uint8Array,options:{executionProviders:string[]}):Promise<{
    readonly inputNames:readonly string[];readonly outputNames:readonly string[];run(input:Record<string,never>):Promise<Record<string,TensorLike>>;release():Promise<void>;
  }>};
}
export interface Options {ort:OrtLike;task?:MadmomTask;assets?:Record<string,Asset>;fetch?:typeof fetch;executionProviders?:string[];onProgress?:(event:Progress)=>void}
export interface AnalysisOptions {signal?:AbortSignal;onProgress?:(event:Progress)=>void}
export type MadmomResult =
  | {task:'key';key:string;keyIndex:number;probabilities:Float32Array}
  | {task:'onsets';onsets:number[];activations:Float32Array;frameRate:100}
  | {task:'chords';chords:Array<{start:number;end:number;label:string}>;chroma:Float32Array;frameRate:10}
  | {task:'downbeats';beats:number[];downbeats:number[];activations:Float32Array;frameRate:100};
export interface MadmomEntry<T extends MadmomTask = MadmomTask> {readonly metadata:Readonly<Record<string,unknown>>;analyze(audio:Float32Array,options?:AnalysisOptions):Promise<Extract<MadmomResult,{task:T}>>;dispose():Promise<void>}
export declare function createMadmom<T extends MadmomTask = 'chords'>(options:Options & {task?:T}):MadmomEntry<T>;
export declare function getTaskMetadata(task:MadmomTask):Readonly<Record<string,unknown>>;
export declare const KEY_LABELS:readonly string[];
export declare const TASKS:readonly MadmomTask[];
export declare const PUBLICATION:Readonly<{repo:string;revision:string|null}>;
export declare const MODELS:Readonly<Partial<Record<MadmomTask,Record<string,Asset>>>>;
