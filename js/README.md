# Native madmom JavaScript inference

Four standalone browser tasks use caller-provided ONNX Runtime and canonical
mono float32 PCM at **44100 Hz**, at least **six seconds**. Source is BSD/MIT;
**neural models and learned CRF assets are CC BY-NC-SA 4.0, noncommercial only**.
The Python package and its NumPy/Torch defaults remain separate and unchanged.
No npm registry publication is required.

## Install from a reviewed source revision

```sh
git clone https://github.com/openmirlab/madmom-infer.git
cd madmom-infer
git checkout <reviewed-source-commit>
# Copy the entire js/ directory, preserving notices, into your app's source tree.
cp -R js ../your-app/src/madmom-infer
cd ../your-app
npm install onnxruntime-web@1.23.2
```

Use the exact source commit recorded with the release/handoff; do not silently
follow a moving branch. The module files are native ESM and require no build.
The host must serve the matching `onnxruntime-web/dist` WASM/runtime assets from
a same-origin static directory, or configure its verified equivalent. For a Vite
application, for example:

```sh
mkdir -p public/ort
cp node_modules/onnxruntime-web/dist/* public/ort/
```

```js
import * as ort from 'onnxruntime-web';
import { createMadmom } from './madmom-infer/index.js';
ort.env.wasm.numThreads = 1;
ort.env.wasm.wasmPaths = new URL('/ort/', location.href).href;

const analyzer = createMadmom({ ort, task: 'chords' });
try {
  // pcm44100 is a finite Float32Array of mono PCM already decoded at 44100 Hz.
  const result = await analyzer.analyze(pcm44100, {
    signal: abortController.signal,
    onProgress: event => console.log(event.stage, event.fraction),
  });
  console.log(result.chords);
} finally {
  await analyzer.dispose();
}
```

`pcm44100` and `abortController` are host-owned inputs, not automatic file decoders.
A 22050 Hz buffer needs actual resampling; changing its metadata is insufficient.
Use HTTPS or localhost for Web Crypto SHA-256 verification. The model's frontend
and native decoder are package-owned, so consumers must not copy/reimplement them.

Publication pins live in `models.js`. Defaults download from
[`openmirlab/madmom-onnx`](https://huggingface.co/openmirlab/madmom-onnx/tree/2a4fa648509169294a8a024cc1f21a18c4ca62d5)
at revision `2a4fa648509169294a8a024cc1f21a18c4ca62d5`, with SHA-256 checked for every file.
New exports receive a new revision and require a deliberate source pin update.
A complete override supplies every required file as `{url, sha256}`; URL-only
changes are rejected. A custom `fetch` can provide offline/cached bytes with the
same identity checks. Assets are verified before creating an ORT session.

## Tasks and native result meaning

| Task | Result | Native meaning |
| --- | --- | --- |
| `key` | `key`, `keyIndex`, `probabilities` | Whole-input 24-class softmax; native major/minor label map, index12=A minor |
| `onsets` | `onsets`, `activations`, `frameRate` | Default CNN picker threshold0.5/combine0.03s on100fps activations |
| `chords` | `chords`, `chroma`, `frameRate` | 25 states:12 major+12 minor+N; native CRF;100ms grid |
| `downbeats` | `beats`, `downbeats`, `activations`, `frameRate` | Complete eight-model BLSTM mean, native100fps DBN over3/4-beat bars |

`getTaskMetadata(task)` exposes meanings without model download. Key labels use
native spellings (`Bb major`, `Db major`, `A minor`, etc.); chord roots instead
use A,A#,B,C,C#,D,D#,E,F,F#,G,G#. Chords are `{start,end,label}` in input-relative
seconds. Their tail can extend less than100ms past the input; native endpoints
and floating-point timestamps are preserved, with no extra half-window offset,
clipping or beat snapping. The grid is not localization accuracy.

Chroma is12 independent sigmoid pitch-class activations, not a chord posterior
or calibrated final-chord confidence. Downbeat inputs are native exclusive
probabilities, not Beat This! logits: no sigmoid or beat-minus-downbeat transform
is applied. Other model families/defaults in the Python package are out of scope.
Arbitrary independent chunks can change CNN context/CRF/DBN results; streaming
and chunk-equivalence are not promised.

## Lifecycle, errors and cancellation

Construction validates task/asset configuration but does not fetch weights.
`analyze` validates finite canonical PCM before model work, lazily loads and
reuses one session. Repeat calls on one instance avoid reload; a failed load can
be retried. `dispose` releases session resources and is idempotent; later analysis
loads again. Overlapping analysis/disposal rejects and must be serialized.
Returned Float32Arrays are independent copies, safe after tensor disposal.

AbortSignal checks surround download, DSP, inference and decoding. Abort prevents
later work or result delivery, but does **not** preempt a synchronous FFT/CRF/DBN
loop or an already executing ORT call. This module has no DOM imports and may be
hosted by a Worker, but Worker execution/termination is not yet verified here;
main-thread use can block the UI. No Safari/Firefox/mobile/WebGPU claim follows
from Chromium/CPU-WASM verification.

## Verification and export tools

```sh
node --test js/tests/*.test.js
uv run --group onnx --group dev python -m pytest tests/test_onnx_export.py -m network -q
uv run --group onnx python tools/export_onnx.py /tmp/madmom-onnx
uv run --group dev python -m pytest tests/test_onnx_export.py -q
```

ONNX dependencies belong to the tool group, not Python runtime requirements.
The exporter compares fresh unpatched NumPy pipelines, preserves all original
parameters, and refuses to replace an existing artifact directory if any numeric
or discrete gate fails. Its two licensed example recordings are fetched only if
not already present in `--fixture-cache`. `--quick` is smoke only; publication
uses the full fixture set including the300s repeat. Additional audio adds gates.

The recorded baseline uses two music sources and duration variants, not dozens
of independent songs or a new accuracy ranking. File decoding/downmix/resampling,
Internet download latency and peak memory are outside the inference comparison.
Copy/install is verified from a separate consumer directory, through this actual
entry's PCM frontend, graph and native decoder; declarations alone are not proof.
