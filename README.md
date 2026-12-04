# madmom-infer

> **Current installation:** `pip install "madmom-infer @ git+https://github.com/openmirlab/madmom-infer.git"`
> OpenMIRLab no longer publishes new versions to PyPI. Any existing PyPI releases are historical snapshots.

**A from-scratch, modernized reimplementation of [madmom](https://github.com/CPJKU/madmom)'s inference-relevant algorithms**

[![License: BSD-2-Clause](https://img.shields.io/badge/License-BSD--2--Clause-blue.svg)](https://opensource.org/licenses/BSD-2-Clause)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)

---

## Why this exists

[madmom](https://github.com/CPJKU/madmom) is a well-regarded MIR (Music Information
Retrieval) / audio-DSP research library out of CPJKU (Johannes Kepler University,
Linz) and OFAI (Vienna). Its algorithms -- spectrogram feature extraction, beat
and downbeat tracking, onset detection, tempo estimation, and more -- are still
widely used and cited. But madmom's PyPI release is roughly 8 years stale, ships
compiled Cython extensions, and is difficult or impossible to install cleanly on
modern Python / numpy / scipy versions.

**madmom-infer** re-derives madmom's inference-relevant algorithms from scratch
against current Python tooling. It is an independent reimplementation, not an
official fork -- see [NOTICE](./NOTICE). The Python implementation reimplements the published algorithms. The separate
JavaScript entry reuses credited MIT DSP and a credited BSD decoder port;
its source notices are retained in `js/THIRD_PARTY_NOTICES.md`.

---

## Acknowledgments

This project stands entirely on the research and engineering of the original
madmom team. madmom-infer reimplements their published algorithms from
scratch -- it does not exist without their work:

- **[madmom](https://github.com/CPJKU/madmom)** by the Department of
  Computational Perception, Johannes Kepler University (JKU), Linz, Austria,
  and the Austrian Research Institute for Artificial Intelligence (OFAI),
  Vienna, Austria -- the original library this project reimplements the
  inference-relevant algorithms of
- **Sebastian Böck, Filip Korzeniowski, Jan Schlüter, Florian Krebs, and
  Gerhard Widmer** -- authors of the algorithms and the paper this project's
  DSP, HMM/DBN decoding, and RNN ensemble code re-derive (see Citation below)
- **[CPJKU/madmom_models](https://github.com/CPJKU/madmom_models)** -- the
  official upstream repository this project downloads pretrained
  `RNNDownBeatProcessor`/`CNNKeyRecognitionProcessor` weights from at
  runtime (never bundled, see
  [What this project will NEVER bundle](#what-this-project-will-never-bundle))

See [NOTICE](./NOTICE) for the full attribution statement, including why this
is an independent reimplementation and not an official fork.

---

## Citation

If you use madmom-infer, please cite the original madmom paper whose
algorithms it reimplements:

```bibtex
@inproceedings{madmom,
   Title = {{madmom: a new Python Audio and Music Signal Processing Library}},
   Author = {B{\"o}ck, Sebastian and Korzeniowski, Filip and Schl{\"u}ter, Jan and Krebs, Florian and Widmer, Gerhard},
   Booktitle = {Proceedings of the 24th ACM International Conference on Multimedia},
   Month = {10},
   Year = {2016},
   Pages = {1174--1178},
   Address = {Amsterdam, The Netherlands},
   Doi = {10.1145/2964284.2973795}
}
```

---

## Features

- **Bit-identical numpy backend**: the reference implementation, verified against
  real (compiled) madmom output via golden-fixture tests -- not "close enough,"
  proven exact or exact-to-a-documented-ULP-bound where BLAS non-associativity
  is the only source of drift
- **Optional torch backend**: a batched, autograd-differentiable,
  device-agnostic reimplementation of the whole audio-in -> activations-out
  chain (framing -> STFT -> filterbank -> log-compression -> RNN/CNN
  ensemble) for every NN-backed task, plus `backend="torch"`/`device=` on
  the numpy processors and `MadmomAnalyzer` themselves (`torch` extra) --
  see [Torch backend](#torch-backend-optional)
- **Restricted, class-allowlisted unpickling** for madmom's own `.pkl` model
  files -- never a bare `pickle.load` against a downloaded, lower-trust artifact
- **Runtime-only weight downloads**, sha256-verified against a pinned known-good
  table, cached under `$XDG_CACHE_HOME/madmom_infer/models/` -- never bundled or
  vendored into this project (see [What this project will NEVER bundle](#what-this-project-will-never-bundle))

---

## Scope

This project targets madmom's **inference** code only:

- Signal processing and feature extraction (framing, STFT, filterbanks,
  log-spectrograms)
- Decoding algorithms (Viterbi-based HMM/DBN beat and downbeat tracking)
- The NN runtime and `RNNDownBeatProcessor` end-to-end (spectrogram frontend ->
  BLSTM ensemble -> DBN decode)
- The CNN runtime (convolution/max-pool/batch-norm/pad/global-average/stride
  layers) and `CNNKeyRecognitionProcessor` end-to-end (spectrogram frontend
  -> CNN -> 24-class major/minor key probabilities + decoded label)
- Onset detection: the full spectral-flux/phase-deviation/complex-domain DSP
  function family, `SpectralOnsetProcessor`, `RNNOnsetProcessor` (online and
  offline RNN ensembles), `CNNOnsetProcessor`, and `OnsetPeakPickingProcessor`
  end-to-end (spectrogram frontend -> onset activation function -> decoded
  onset times)
- Beat tracking: `RNNBeatProcessor` (online and offline RNN ensembles),
  `DBNBeatTrackingProcessor` (beat-only, reusing the same HMM machinery as
  downbeat tracking), `MultiModelSelectionProcessor` end-to-end (spectrogram
  frontend -> beat activation function -> decoded beat times),
  `BeatTrackingProcessor`/`BeatDetectionProcessor` (tempo-driven, look-
  aside/look-ahead beat alignment, no HMM), and `CRFBeatDetectionProcessor`
  (a numpy-ported Conditional-Random-Field Viterbi decode over several
  candidate tempo intervals)
- Tempo estimation: `TempoEstimationProcessor` with all 3 shipped histogram
  modes -- autocorrelation (`ACFTempoHistogramProcessor`), resonating comb
  filters (`CombFilterTempoHistogramProcessor`, backed by a numpy port of
  madmom's comb-filter Cython module), and DBN-based
  (`DBNTempoHistogramProcessor`, reusing `DBNBeatTrackingProcessor`)
- Chroma extraction: classic pitch-class-profile chroma (`PitchClassProfile`/
  `HarmonicPitchClassProfile`), a deep-neural-network chroma extractor
  (`DeepChromaProcessor`), and Compressed Log Pitch chroma
  (`CLPChroma`/`CLPChromaProcessor`, a pure-DSP, time-domain-filterbank-based
  chroma feature)
- Chord recognition: a numpy Conditional Random Field decoder
  (`ConditionalRandomField`) backing two full audio-in, chord-segments-out
  pipelines -- `DeepChromaProcessor` -> `DeepChromaChordRecognitionProcessor`,
  and `CNNChordFeatureProcessor` -> `CRFChordRecognitionProcessor`
- `RNNBarProcessor`: an alternative, GRU-based joint beat/downbeat model
  (beat-synchronous percussive + harmonic features, the harmonic branch built
  on `CLPChromaProcessor` above) as a full audio-in alternative to
  `RNNDownBeatProcessor`
- Piano note transcription: `RNNPianoNoteProcessor` (RNN onset activations,
  decoded by `NoteOnsetPeakPickingProcessor`/`NotePeakPickingProcessor`) and
  `CNNPianoNoteProcessor` (a multi-task CNN producing per-pitch note/onset/
  offset activations, decoded by `ADSRNoteTrackingProcessor`'s
  attack-decay-sustain-release HMM, reusing the same Viterbi decoder as beat/
  downbeat tracking)
- Rhythmic pattern tracking: `PatternTrackingProcessor` (a Gaussian-Mixture-
  Model observation model -- `ml/gmm.py`'s forward-inference-only numpy `GMM`
  -- combined with a multi-band spectral-flux frontend
  (`MultiBandSpectrogram`/`MultiBandSpectrogramProcessor`) to jointly track
  beats, downbeats, AND the rhythmic pattern/meter itself) and
  `DBNBarTrackingProcessor` (decode downbeats from pre-determined beat
  positions plus a downbeat activation function, e.g. `RNNBarProcessor`'s
  output, across several candidate bar lengths)
- MFCC/cepstral features: `Cepstrogram`/`CepstrogramProcessor` (a generic
  DCT-of-spectrogram transform) and `MFCC`/`MFCCProcessor` (the standard
  Mel-filter -> log -> DCT pipeline, reusing the Mel filterbank above)
- Harmonic/percussive source separation: `HarmonicPercussiveSourceSeparation`
  (alias `HPSS`) -- median-filter-based `slices()`/`masks()` (Fitzgerald
  2010)

Out of scope, forever:

- **`madmom.evaluation.*`** -- madmom's F-measure/precision-recall research
  evaluation metrics (~4447 lines). This is tooling for *scoring* MIR research
  output, not for inference, and is not part of this project's scope.
- Training-only code. Madmom itself has essentially no gradient-based training
  code to port (its neural-net layers are forward-inference-only already).

Every inference-relevant public class/function in upstream madmom's
`features/`, `audio/`, and `ml/` packages is now ported (or documented as
permanently excluded, see above) -- the numpy backend is feature-complete
against a real madmom 0.17.dev0 install's own surface, and remains the
default and reference implementation. The optional torch backend (`torch`
extra, see [Torch backend](#torch-backend-optional)) now covers the whole
audio-in -> activations-out chain for every NN-backed task, including a
custom GRU/LSTM (with peephole connections) forward pass -- `torch.nn.LSTM`
has no peephole-connection equivalent, so this needed a hand-written cell,
not a drop-in swap. Viterbi/DBN/CRF decoding stays numpy-only, permanently:
it is sequential and discrete-state, with no GPU/autograd benefit to speak
of. The Viterbi decoder keeps observation densities compact and maps them to
states one frame at a time, preserving whole-song decoding without allocating
a second frames-by-states matrix; long files therefore retain the global beat
path without requiring independent chunk decoding.

---

## Install

```bash
pip install "madmom-infer @ git+https://github.com/openmirlab/madmom-infer.git"

# with the optional torch backend
pip install "madmom-infer[torch] @ git+https://github.com/openmirlab/madmom-infer.git"
```

---

## Quick Start

The task-level API is the shortest route from audio to a musical result. It
accepts paths, NumPy arrays, and metadata-bearing `Signal` objects; always pass
`sample_rate` for arrays. Audio is converted to the rate required by the
pretrained pipelines automatically.

```python
import madmom_infer as mm

beats = mm.detect_beats("track.wav", sample_rate=44100)
tempo = mm.estimate_tempo("track.wav", sample_rate=44100)
key = mm.detect_key("track.wav", sample_rate=44100)

# Reuse loaded models and shared intermediate results for several tasks.
result = mm.MadmomAnalyzer(tasks=["beats", "tempo", "key"])(
    "track.wav", sample_rate=44100
)
print(result.beats, result.tempo, result.key)
```

For an explicit model lifecycle, use the analyzer as a context manager. The
`load()` step downloads and verifies any required checkpoints, `infer()` runs
only when the session is ready, and `release()`/`close()` drops in-memory
processors while preserving the disk cache:

```python
with mm.MadmomAnalyzer(tasks=["beats", "tempo"]) as session:
    result = session.infer("track.wav", sample_rate=44100)
    print(session.status)  # ready
# session is released here; cached checkpoint files remain on disk
```

Checkpoint metadata is release-pinned inside this package. Inspect it with
`mm.checkpoint_catalog()` or cache state with `mm.cache_info()`. Download
helpers accept an explicit cache root and URL override while always verifying
the pinned SHA-256 digest, so an integration layer can customize storage or
transport without adding a shared runtime dependency.

The source of that metadata is the package-owned machine-readable file
`madmom_infer/config/checkpoints.toml`. It records each model key, artifact
path, URL base, checksum, license, provenance, and source revision. Validate
the installed file (or a proposed replacement) with
`mm.validate_checkpoint_config(path)`; runtime never consults a central or
live catalog.

Each one-shot call above (`detect_beats`, `estimate_tempo`, ...) builds and
discards its own `MadmomAnalyzer` internally -- convenient for a single call,
but it reloads models every time. Processing many files, or several tasks on
the same audio, should go through one `MadmomAnalyzer` instance instead (as
above), so models load once and shared intermediates (beat activations for
`beats`+`tempo`, chroma for `chroma`+`chords`) aren't recomputed.

The complete task vocabulary is `onsets`, `beats`, `downbeats`, `tempo`,
`key`, `chords`, `notes`, `chroma`, `mfcc`, and `hpss`. Unlike the other nine,
`mfcc()` and `hpss()` also accept an existing `Spectrogram` directly (skipping
re-normalization); the other task functions and `MadmomAnalyzer` only take raw
audio. The original madmom-style processors below remain supported for
custom models, decoders, and pipeline composition.

Downbeat analysis can optionally decode independent meter hypotheses in
parallel. The default stays sequential to preserve the lowest transient host
memory use. With several candidates such as `(3, 4, 6)`, use two threads as a
balanced latency setting or one thread per candidate when latency matters more
than RAM:

```python
result = mm.MadmomAnalyzer(
    tasks=("downbeats", "tempo"),
    beats_per_bar=(3, 4, 6),
    downbeat_decoder_threads=2,
)("track.wav")
```

This only parallelizes the CPU HMM decoders; it does not change their paths or
move them to the GPU. In a three-run direct benchmark on a 270-second file,
Torch CUDA end-to-end time was 18.76 s with one decoder thread, 15.37 s with
two, and 12.75 s with three. Two threads kept peak host RSS effectively flat;
three added about 653 MiB. Incremental VRAM stayed at 2333 MiB in all modes.
The full result was identical across thread counts.

The same CPU decoder can use an exact, runtime-compiled recurrence when the
optional Numba extra is installed:

```bash
pip install "madmom-infer[numba] @ git+https://github.com/openmirlab/madmom-infer.git"
```

```python
result = mm.MadmomAnalyzer(
    tasks=("downbeats", "onsets", "tempo"),
    beats_per_bar=(3, 4, 6),
    tempo_from_downbeat_activations=True,
    downbeat_decoder_threads=3,
    fast_viterbi=True,
)("track.wav")
```

`fast_viterbi=True` preserves the exact Viterbi path and log probability. It
works with either NumPy or Torch neural frontends because decoding remains on
the CPU; installations without Numba, Python 3.9, and compiler failures fall
back to the existing NumPy implementation. Compilation is cached after first
use. On the fixed 270-second input, three-run full NumPy pipeline median time
fell from 37.11 to 30.92 seconds with three decoder threads. Peak RSS rose from
2.79 to 2.89 GiB, and an empty Numba cache completed in 31.51 seconds. The
downbeats, onsets, and tempo output hashes were identical.

CUDA inference can additionally opt into fused recurrent gate updates:

```python
result = mm.MadmomAnalyzer(
    tasks=("downbeats", "tempo"),
    beats_per_bar=(3, 4, 6),
    backend="torch",
    device="cuda",
    fast_recurrent=True,
    fast_viterbi=True,
    downbeat_decoder_threads=2,
)("track.wav")
```

`fast_recurrent=True` is a best-effort inference accelerator, not a new model.
It applies only to CUDA float32 no-grad stacked peephole LSTMs. CPU, autograd,
unsupported models, and installations without a working Triton compiler fall
back to the existing eager Torch implementation. The option is off by default
because fused long-sequence arithmetic is not bit-identical: on the fixed
270-second input, decoded downbeats stayed exact while raw activations had mean
absolute drift 0.000216 and maximum drift 0.071. When combined with the already
approximate `tempo_from_downbeat_activations=True`, leading tempo candidates
stayed fixed but low-ranked strengths/order moved slightly.

The same three-run benchmark fell from 18.76 to 15.25 seconds with one decoder
thread, or from 12.75 to 9.22 seconds with three. Incremental VRAM fell from
2333 to 2279 MiB; an empty Triton cache completed in 9.95 seconds, including
first-call compilation.

Installing both `madmom-infer[torch,numba]` and enabling `fast_viterbi=True`
removes the remaining CPU decoder wait without changing its result. In a
three-run interleaved A/B with the fused CUDA frontend and three decoder
threads fixed, median time fell from 10.27 to 4.28 seconds. All three task
hashes stayed identical and incremental VRAM was unchanged at 1864 MiB in
every run.

```python
from madmom_infer.features.downbeats import (
    RNNDownBeatProcessor,
    DBNDownBeatTrackingProcessor,
)

rnn = RNNDownBeatProcessor()
activations = rnn("track.wav")

dbn = DBNDownBeatTrackingProcessor(beats_per_bar=[3, 4], fps=100)
beats = dbn(activations)  # (time, beat_number_in_bar) pairs
```

The `RNNDownBeatProcessor`'s BLSTM ensemble weights are fetched from the
official [CPJKU/madmom_models](https://github.com/CPJKU/madmom_models)
repository on first use, sha256-verified, and cached locally -- no separate
download step needed. See
[What this project will NEVER bundle](#what-this-project-will-never-bundle)
for the licensing terms that apply to those weights.

### Key detection

```python
from madmom_infer.features.key import (
    CNNKeyRecognitionProcessor,
    key_prediction_to_label,
)

key_proc = CNNKeyRecognitionProcessor()
prediction = key_proc("track.wav")  # (1, 24) major/minor key probabilities
key_prediction_to_label(prediction)  # e.g. "E major"
```

Same runtime-download/sha256/caching story as `RNNDownBeatProcessor` above,
via `madmom_infer/models.py`'s `key_cnn()`.

### Onset detection

```python
from madmom_infer.features.onsets import (
    CNNOnsetProcessor,
    OnsetPeakPickingProcessor,
)

onset_proc = CNNOnsetProcessor()
activations = onset_proc("track.wav")

peak_picking = OnsetPeakPickingProcessor(fps=100)
onset_times = peak_picking(activations)  # onset times [seconds]
```

`RNNOnsetProcessor()` (bidirectional ensemble) and `RNNOnsetProcessor(online=True)`
(a smaller, causal ensemble) are drop-in alternatives to `CNNOnsetProcessor`
above -- same `activations -> OnsetPeakPickingProcessor` decode step. For
direct access to the underlying pure-DSP onset detection functions (no
pretrained weights needed at all), see `SpectralOnsetProcessor`:

```python
from madmom_infer.features.onsets import SpectralOnsetProcessor

sodf = SpectralOnsetProcessor(onset_method="superflux")
activations = sodf("track.wav")
```

Same runtime-download/sha256/caching story as `RNNDownBeatProcessor`/
`CNNKeyRecognitionProcessor` above for `RNNOnsetProcessor`/`CNNOnsetProcessor`,
via `madmom_infer/models.py`'s `onsets_rnn()`/`onsets_brnn()`/`onsets_cnn()`.

### Beat tracking

```python
from madmom_infer.features.beats import RNNBeatProcessor, DBNBeatTrackingProcessor

beat_proc = RNNBeatProcessor()
activations = beat_proc("track.wav")

dbn = DBNBeatTrackingProcessor(fps=100)
beat_times = dbn(activations)  # beat times [seconds]
```

`RNNBeatProcessor(online=True)` is a smaller, causal ensemble, a drop-in
alternative to the bidirectional default above -- same
`activations -> DBNBeatTrackingProcessor` decode step. Same runtime-download/
sha256/caching story as the processors above, via `madmom_infer/models.py`'s
`beats_lstm()`/`beats_blstm()`.

`CRFBeatDetectionProcessor` and `BeatTrackingProcessor`/
`BeatDetectionProcessor` are drop-in alternatives to `DBNBeatTrackingProcessor`
above -- same `activations -> beat_times` decode step, different decoding
algorithm (a Conditional-Random-Field Viterbi decode over several candidate
tempo intervals, or a non-HMM tempo-driven look-aside/look-ahead alignment,
respectively):

```python
from madmom_infer.features.beats import CRFBeatDetectionProcessor

crf = CRFBeatDetectionProcessor(fps=100)
beat_times = crf(activations)
```

### Pattern tracking

```python
from madmom_infer.audio.signal import SignalProcessor
from madmom_infer.audio.spectrogram import (
    LogarithmicSpectrogramProcessor,
    MultiBandSpectrogramProcessor,
    SpectrogramDifferenceProcessor,
)
from madmom_infer.features.downbeats import PatternTrackingProcessor
from madmom_infer.models import patterns_ballroom
from madmom_infer.processors import SequentialProcessor

pre_proc = SequentialProcessor([
    SignalProcessor(num_channels=1, sample_rate=44100),
    LogarithmicSpectrogramProcessor(),
    SpectrogramDifferenceProcessor(positive_diffs=True),
    MultiBandSpectrogramProcessor(crossover_frequencies=[270]),
])
features = pre_proc("track.wav")

pattern_proc = PatternTrackingProcessor(patterns_ballroom(), fps=50)
beats = pattern_proc(features)  # (time, beat_number_in_bar) pairs
```

Jointly tracks beats, downbeats, AND the rhythmic pattern/meter itself, via a
Gaussian-Mixture-Model observation model (`madmom_infer.ml.gmm.GMM`,
forward-inference-only) rather than an RNN. `patterns_ballroom()` downloads
(and sha256-verifies) madmom's `PATTERNS_BALLROOM` GMM files -- NOT neural
network weights, but still CC BY-NC-SA-licensed, same
runtime-download/caching story as every other model family above (see
[What this project will NEVER bundle](#what-this-project-will-never-bundle)).

### Tempo estimation

```python
from madmom_infer.features.beats import RNNBeatProcessor
from madmom_infer.features.tempo import TempoEstimationProcessor

beat_proc = RNNBeatProcessor()
activations = beat_proc("track.wav")

tempo_proc = TempoEstimationProcessor(fps=100)  # comb-filter histogram, default
tempi = tempo_proc(activations)  # [[bpm, strength], ...], strongest first
```

Pass `method="acf"` or `method="dbn"` for the autocorrelation or DBN-based
histogram modes instead of the default resonating-comb-filter one.

### Chroma extraction

```python
from madmom_infer.audio.chroma import DeepChromaProcessor

chroma_proc = DeepChromaProcessor()
chroma = chroma_proc("track.wav")  # (num_frames, 12) chroma vectors
```

Two more chroma flavors are available: `CLPChromaProcessor()` (pure DSP, no
pretrained weights -- Compressed Log Pitch chroma, needs `ffmpeg` on `PATH`
for its internal semitone-filterbank resampling), and
`PitchClassProfile`/`HarmonicPitchClassProfile` (hand-designed filterbank
weighting on top of a plain `Spectrogram`, no pretrained weights either):

```python
from madmom_infer.audio.chroma import CLPChromaProcessor
from madmom_infer.audio.spectrogram import Spectrogram
from madmom_infer.audio.chroma import PitchClassProfile

clp_proc = CLPChromaProcessor(fps=50)
clp_chroma = clp_proc("track.wav")

spec = Spectrogram("track.wav", frame_size=2048, fps=100)
pcp = PitchClassProfile(spec)
```

Same runtime-download/sha256/caching story as the processors above for
`DeepChromaProcessor`, via `madmom_infer/models.py`'s `chroma_dnn()`.

### Chord recognition

```python
from madmom_infer.audio.chroma import DeepChromaProcessor
from madmom_infer.features.chords import DeepChromaChordRecognitionProcessor
from madmom_infer.processors import SequentialProcessor

chroma_proc = DeepChromaProcessor()
decode = DeepChromaChordRecognitionProcessor()
chord_rec = SequentialProcessor([chroma_proc, decode])

chords = chord_rec("track.wav")
# structured array of (start, end, label) segments, e.g.:
# [(0.0, 1.6, 'F:maj'), (1.6, 2.5, 'A:maj'), (2.5, 4.1, 'D:maj')]
```

`CNNChordFeatureProcessor` -> `CRFChordRecognitionProcessor` is a drop-in
alternative chain (a learned CNN feature extractor instead of deep chroma,
decoded by a separately-trained CRF model). Same runtime-download/sha256/
caching story as the processors above, via `madmom_infer/models.py`'s
`chords_dccrf()`/`chords_cnn_feat()`/`chords_cfcrf()`.

### Piano note transcription

```python
from madmom_infer.features.notes import (
    CNNPianoNoteProcessor,
    ADSRNoteTrackingProcessor,
)

cnn_proc = CNNPianoNoteProcessor()
activations = cnn_proc("track.wav")  # (num_frames, 88, 3): note/onset/offset

adsr = ADSRNoteTrackingProcessor()
notes = adsr(activations)  # (time, MIDI_pitch, duration) triples
```

An RNN alternative is also available -- `RNNPianoNoteProcessor()` produces a
`(num_frames, 88)` onset activation function (one column per piano key,
MIDI note 21..108), decoded by peak-picking instead of an HMM:

```python
from madmom_infer.features.notes import (
    RNNPianoNoteProcessor,
    NoteOnsetPeakPickingProcessor,
)

rnn_proc = RNNPianoNoteProcessor()
activations = rnn_proc("track.wav")

peak_pick = NoteOnsetPeakPickingProcessor(fps=100, pitch_offset=21)
onsets = peak_pick(activations)  # (time, MIDI_pitch) pairs
```

Same runtime-download/sha256/caching story as the processors above, via
`madmom_infer/models.py`'s `notes_brnn()`/`notes_cnn()`.

### MFCC / cepstral features

Pure DSP, no pretrained weights:

```python
from madmom_infer.audio.spectrogram import Spectrogram
from madmom_infer.audio.cepstrogram import MFCC, Cepstrogram

mfcc = MFCC("track.wav", sample_rate=44100)  # (num_frames, 30) MFCCs

spec = Spectrogram("track.wav")
cepstrogram = Cepstrogram(spec)  # DCT of the plain magnitude spectrogram
```

### Harmonic/percussive source separation

```python
import numpy as np
from madmom_infer.audio.spectrogram import Spectrogram
from madmom_infer.audio.hpss import HPSS

spec = Spectrogram("track.wav")
hpss = HPSS()  # alias for HarmonicPercussiveSourceSeparation
harmonic_slice, percussive_slice = hpss.slices(np.asarray(spec))
harmonic_mask, percussive_mask = hpss.masks(harmonic_slice, percussive_slice)
harmonic = np.asarray(spec) * harmonic_mask
percussive = np.asarray(spec) * percussive_mask
```

`HPSS().process()` composes the same `slices()` and `masks()` operations and
returns the harmonic and percussive spectrograms directly.

### Torch backend (optional)

Install the extra first: `pip install "madmom-infer[torch] @ git+https://github.com/openmirlab/madmom-infer.git"` (or `uv sync
--extra dev --extra torch` for development).

#### Differentiable frontend

```python
import torch
from madmom_infer.torch import rnn_downbeat_frontend

# mono, float, 44.1kHz waveform: (batch, num_samples)
waveform = torch.randn(2, 44100)

frontend = rnn_downbeat_frontend(dtype=torch.float32)  # matches
                                                        # RNNDownBeatProcessor's
                                                        # 3-branch DSP cascade
features = frontend(waveform)  # (2, 100, 314), differentiable w.r.t. waveform
```

Because it is a plain differentiable `nn.Module`, the frontend can sit
inside a training loop -- e.g. learning a per-band gain on top of the fixed
filterbank (a toy illustration, not a claim that madmom's own filterbank
should be retrained):

```python
import torch
from madmom_infer.torch.audio.frontend import SpectrogramFrontend

frontend = SpectrogramFrontend(frame_size=2048, fps=100, num_bands=12,
                                dtype=torch.float32)
band_gain = torch.nn.Parameter(torch.ones(2 * frontend.num_bands))
optimizer = torch.optim.Adam([band_gain], lr=1e-2)

waveform = torch.randn(4, 44100)
target = torch.zeros(4, 100, 2 * frontend.num_bands)

for _ in range(50):
    optimizer.zero_grad()
    feats = frontend(waveform) * band_gain  # gradient flows through the STFT
    loss = torch.nn.functional.mse_loss(feats, target)
    loss.backward()
    optimizer.step()
```

**What it covers** (`madmom_infer/torch/audio/frontend.py`): framing (exact
`FramedSignal` hop/origin semantics, with integer-hop frames represented as
a padded `Tensor.unfold` view rather than retained dense gather maps), complex
STFT (window, FFT size,
optional circular shift), filterbank application, log compression, and the
temporal difference stage, individually as functional building blocks
(`frame_signal`, `stft`, `apply_filterbank`, `log_compress`,
`temporal_difference`) plus the composed `SpectrogramFrontend` module and
the `rnn_downbeat_frontend()` factory that mirrors `RNNDownBeatProcessor`'s
3-branch (1024/2048/4096-sample, 3/6/12-bands-per-octave) cascade exactly,
producing the same 314-dimensional feature vector real madmom's RNN
ensemble consumes.

**What the frontend explicitly does NOT cover** (see
`madmom_infer/torch/__init__.py`):
- Audio loading/downmixing/resampling (`SignalProcessor`) -- the frontend
  takes an already-mono, already-resampled float waveform tensor directly.
- Byte-identical numeric parity with the numpy backend at every precision:
  the two use different underlying FFT/BLAS libraries (`torch.fft` vs
  `scipy.fft`/BLAS), so outputs agree to a documented tolerance
  (`tests/test_torch_frontend.py`: ~2.3e-6 max absolute difference at
  float32, ~1e-10 at float64 against a float64-only numpy test harness --
  see that file's module docstring for why numpy's *shipped* classes cannot
  produce a genuine float64 baseline to begin with), not bit-for-bit.

#### NN forward pass and end-to-end pipelines

`madmom_infer.torch.ml.nn.to_torch` converts an already-loaded numpy
`NeuralNetwork`/`NeuralNetworkEnsemble` (or a raw processor-graph, e.g.
`CNNPianoNoteProcessor`'s multi-task pickle) into an equivalent
differentiable, GPU-capable `torch.nn.Module` -- including a hand-written
GRU/LSTM cell loop, since madmom's peephole-connected LSTM has no
`torch.nn.LSTM` equivalent:

```python
import torch
from madmom_infer.ml.nn import NeuralNetworkEnsemble
from madmom_infer.models import beats_blstm
from madmom_infer.torch.ml.nn import to_torch

ensemble = NeuralNetworkEnsemble.load(beats_blstm())
module = to_torch(ensemble, trainable=True)  # nn.Parameter, not frozen buffers
```

`to_torch(..., fast_recurrent=True)` exposes the same fused recurrent request
for direct module users. Grad-enabled calls still use eager Torch and preserve
autograd even when the option is set.

`madmom_infer.torch.features.build_pipeline(name, **kwargs)` composes the
frontend and `to_torch` into one differentiable, audio-in ->
activations-out `nn.Module` per NN-backed task (`"downbeats"`, `"beats"`,
`"onsets_rnn"`, `"onsets_cnn"`, `"key"`, `"chroma"`, `"chords_feat"`,
`"notes_rnn"`, `"notes_cnn"`); `TorchPipelineProcessor` wraps one of these
back into a numpy-in/numpy-out `Processor` for drop-in use anywhere a
numpy processor stage is expected.

#### `backend="torch"` on the numpy processors and `MadmomAnalyzer`

Every NN-backed processor (`RNNDownBeatProcessor`, `RNNBarProcessor`,
`RNNBeatProcessor`, `RNNOnsetProcessor`, `CNNOnsetProcessor`,
`CNNKeyRecognitionProcessor`, `DeepChromaProcessor`,
`CNNChordFeatureProcessor`, `RNNPianoNoteProcessor`,
`CNNPianoNoteProcessor`) and `MadmomAnalyzer` itself accept
`backend="numpy"` (default, unchanged) or `backend="torch"` plus
`device=`. Use `"auto"` to select CUDA when available, otherwise CPU, or
explicitly request `"cpu"`, `"cuda"`, or `"cuda:N"` (zero-based index).
Equivalent `torch.device` objects are accepted. An unavailable CUDA device,
invalid index, or unsupported device (including Apple MPS) raises `ValueError`
before model lookup. Explicit CUDA never silently falls back to CPU.
`device=None` keeps existing placement: normally CPU for newly built
processors, or the supplied module's device for `TorchPipelineProcessor`.
An explicit adapter device moves both its module and inputs together.
Automatic and bare `"cuda"` choices retain the CUDA index selected at
construction even if the caller later changes Torch's current device.
`MadmomAnalyzer` remains lazy and resolves devices when it builds a processor:

```python
from madmom_infer.features.beats import RNNBeatProcessor

act = RNNBeatProcessor(backend="torch", device="auto")("track.wav")
```

```python
from madmom_infer.api import MadmomAnalyzer

with MadmomAnalyzer(tasks=("beats", "downbeats", "key"),
                    backend="torch", device="cuda") as analyzer:
    result = analyzer("track.wav")
```

**What stays numpy regardless of `backend`**: the DBN/HMM/CRF decoders
(`DBNBeatTrackingProcessor`, `DBNDownBeatTrackingProcessor`,
`CRFChordRecognitionProcessor`, ...), peak-picking, tempo histograms, MFCC,
and HPSS -- sequential/discrete-state DSP with no autograd/batching
benefit. `RNNBarProcessor(backend="torch")` is a partial case: its
frontend (beat-synchronous percussive/harmonic features, built on an
ffmpeg-subprocess resample + `scipy.signal.filtfilt`) is not
torch-portable and always stays numpy; only its two GRU
`NeuralNetworkEnsemble`s run through torch.

`import madmom_infer` never imports torch -- `backend="torch"` reaches
`madmom_infer.torch` lazily, only when actually used, raising a clear
`ImportError` with an install hint if the `torch` extra isn't installed.

**Two measured numeric notes:**
- On Ampere+ GPUs, torch's own default (`torch.backends.cudnn.allow_tf32`/
  `torch.backends.cuda.matmul.allow_tf32` both `True`) makes the CNN-heavy
  pipelines (`onsets_cnn`, `key`, `notes_cnn`) drift up to ~1e-3 from the
  numpy reference on CUDA, dropping to ~1e-6 with both flags forced
  `False`; decoded results matched either way in every case measured. This
  project's library code never mutates those global flags itself -- set
  them yourself if you need the tighter tolerance, or pass
  `--allow-tf32`/omit it on `tools/compare_torch_backend.py`.
- The beats BLSTM ensemble is numerically ill-conditioned on some inputs:
  on a percussion-free keyboard loop, a 5e-7 perturbation of the INPUT
  changes the numpy reference's own output by up to 1.6e-2. Torch-vs-numpy
  activation diffs as large as ~1e-2 are expected on such audio and are
  not a backend-parity bug; decoded beats still matched exactly in every
  case tested.

As with the numpy backend, madmom's own pretrained weights stay **CC
BY-NC-SA 4.0** regardless of which backend loads them -- `to_torch`/
`build_pipeline` download through the same sha256-verified,
runtime-only `madmom_infer.models` registry, never bundled (see
[What this project will NEVER bundle](#what-this-project-will-never-bundle)).

---

## JavaScript / browser inference

A separate native ES-module entry provides the four verified model paths:
`key`, `onsets`, `chords` (DeepChroma + CRF), and `downbeats` (eight-model
BLSTM + native DBN). It owns audio preprocessing, ONNX inference and native
postprocessing. Python APIs and their NumPy/Torch defaults are unchanged.

**The model and learned CRF assets are CC BY-NC-SA 4.0: noncommercial use only.**
The source-code BSD/MIT notices do not change the model license. Canonical input
is finite mono float32 PCM at **44100 Hz**, with a verified minimum of six seconds.
Decoding a media file, downmixing and resampling belong to the host application;
never relabel an existing 22050 Hz buffer as 44100 Hz.

See [JavaScript installation and usage](js/README.md) for source-copy installation,
caller-provided ONNX Runtime, integrity-checked model acquisition, result meaning,
resource reuse and cancellation boundaries. No npm registry package is required.
Only Chromium with `onnxruntime-web@1.23.2` CPU WASM is verified; mobile, WebGPU,
streaming and interruptible synchronous DSP/DBN are not claimed.

## What this project will NEVER bundle

madmom's own pretrained model weights (`.pkl` and similar files) are licensed
**CC BY-NC-SA 4.0 (non-commercial)** by the original authors -- a separate,
more restrictive license than madmom's BSD-2-Clause source code. **This is a
permanent policy**: madmom-infer will never bundle, vendor, or redistribute
any of madmom's own pretrained weights, for any reason. See
[NOTICE](./NOTICE) for the full statement.

Instead (`madmom_infer/models.py`), weights are downloaded at **runtime**, on
demand, directly from the official
[CPJKU/madmom_models](https://github.com/CPJKU/madmom_models) GitHub
repository, cached locally under `$XDG_CACHE_HOME/madmom_infer/models/`
(never inside this project's own package or git history), with sha256
verification against a pinned known-good table. **The downloaded weight
bytes remain CC BY-NC-SA 4.0 -- non-commercial use only -- regardless of
madmom-infer's own BSD-2-Clause license**, which covers only this project's
source code, never the weights it fetches at runtime. See
[NOTICE](./NOTICE) and `madmom_infer/models.py`'s module docstring for the
full statement.

---

## Development

Maintainer plans and retained research live in the connected Shape workspace.
Resolve this checkout through the machine-local workspace registry as described
in `CLAUDE.md`. Package code, regression fixtures and maintained documentation
remain in this repository.

This project uses [uv](https://docs.astral.sh/uv/):

```bash
uv sync
uv run python -c "import madmom_infer; print(madmom_infer.__version__)"
uv run pytest -v
```

Pull requests and pushes to `main` run `.github/workflows/tests.yml` across
Python 3.9–3.13 with CPU Torch installed. PR and release verification use
`ubuntu-24.04`, which has the Python 3.9 installation builds missing from the
newer `ubuntu-latest` image. The Python support range is unchanged.
The PR workflow runs the offline suite (including
device-policy tests), builds a wheel from the sdist, and checks the installed
wheel's public API and checkpoint data outside the checkout. This workflow
only tests and builds. `release-check.yml` separately verifies published GitHub
releases or a manually selected source revision; it does not upload packages to
PyPI. Install the maintained package from GitHub source as shown above.

The default `pytest` run above is fully offline (network-marked tests
deselected by `pyproject.toml`; this is what CI runs). To also exercise the
network-dependent tests against real, freshly-downloaded madmom weights, run
`uv run pytest -m network -v`. To exercise the optional torch backend,
install it first (`uv sync --extra dev --extra torch`), then run
`uv run pytest tests/test_torch_frontend.py -v` (differentiable frontend,
offline) and `uv run pytest -m network tests/test_torch_nn.py
tests/test_torch_pipelines.py tests/test_torch_backend.py -v` (NN forward
pass, end-to-end pipelines, and `backend="torch"` on the numpy processors --
needs downloaded weights). See CLAUDE.md for the full verification
picture, including the reference-venv cross-BLAS proof.

The committed CPU device-dispatch regression covers real music and exact
silence through the beat processor, RNNBar, and direct key adapter. It records
the original port's outputs, not upstream goldens, and preserves RNNBar's
final NaN sentinel. Replay with cached weights and the recorded environment:

```bash
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
python tools/verify_device_baseline.py --device cpu
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 \
python tools/verify_device_baseline.py --device auto
```

The corresponding offline tests skip explicitly on other CPU/build versions
or missing cached weights; device-policy unit tests remain portable and need
no weights. See [fixture provenance](tests/fixtures/device_dispatch/README.md).

The same six music/silence cases were also checked on one RTX 4090: repaired
`auto` and `cuda:0` outputs matched the original port's explicit-CUDA outputs
exactly, with model placements verified as `cuda:0`. This is a single-GPU
dispatch regression check, not full-model upstream accuracy verification.

Two older floating goldens (GMM scores and framed SPL) require their separately
verified reference environment: native math libraries and CPU dispatch can
change the last bit. Portable analytic/discrete checks remain in every CI job;
framed energy/RMS comparisons remain exact. The original NPZ files are unchanged.
For strict replay without pytest, run `tests/_legacy_fixture_reference.py`
with the recorded reference interpreter and four OpenMP/OpenBLAS threads.

---

## License

BSD-2-Clause. See [LICENSE](./LICENSE). Note: this covers madmom-infer's
source code only -- see
[What this project will NEVER bundle](#what-this-project-will-never-bundle)
above regarding madmom's separately-licensed pretrained weights.

---

## Support

For issues and questions:
- **GitHub Issues**: [github.com/openmirlab/madmom-infer/issues](https://github.com/openmirlab/madmom-infer/issues)

---
