# JavaScript inference attribution

The reference DSP (`spectral.js`, `mel.js`, `frames.js`, `peaks.js`) was extracted
without changing its numerical operations from the MIT-licensed audiorective
implementation, commit `399872077ae2800f98a53885e8662cb24c38da12`:
https://github.com/rytho-ai/audiorective/tree/399872077ae2800f98a53885e8662cb24c38da12/packages/analysis/src

Copyright (c) 2026 audiorective

This entry reproduces native madmom algorithms. Key recognition, onsets and
DeepChroma/CRF follow the credited native package; the downbeat DBN adaptation
uses native100fps probabilities and its original logarithmic tempo grid.

MIT License

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.


## DBN postprocessor

`dbn.js` ports audiorective's TypeScript implementation at commit
`f7f160c7e6f459564b00b67c32288a891e6c4ed3` (MIT; notice above),
which follows madmom's bar-state/transition/observation models, Viterbi decoder
and downbeat tracking. The numeric operations and compressed back-pointer
strategy are preserved; TypeScript annotations were removed and the shared
frame-rate import uses this repository's ESM module. Tests/rounded logit goldens
were ported from the same audiorective commit. They contain no audio recording.

Source: https://github.com/rytho-ai/audiorective/blob/f7f160c7e6f459564b00b67c32288a891e6c4ed3/packages/analysis/src/beat-this/dbn.ts

madmom source: https://github.com/CPJKU/madmom/tree/27f032e8947204902c675e5e341a3faf5dc86dae

The port's original header credits Copyright (c) 2012-2016 Department of
Computational Perception, Johannes Kepler University, Linz, Austria, and Austrian
Research Institute for Artificial Intelligence (OFAI). Its BSD-3 shorthand differs
from that pinned madmom LICENSE: the actual source-code notice has **two** BSD
clauses and is reproduced verbatim below. No third clause has been invented.
This entry DOES use madmom neural and CRF files, separately licensed CC BY-NC-SA4.0. The Python/JS source package does not bundle those bytes; the separately hosted conversions retain attribution, noncommercial and ShareAlike terms.

Citation: Sebastian Böck, Florian Krebs and Gerhard Widmer,
"Joint Beat and Downbeat Tracking with Recurrent Neural Networks", ISMIR 2016.

### madmom source-code license (verbatim)

Copyright (c) 2012-2014 Department of Computational Perception,
Johannes Kepler University, Linz, Austria and Austrian Research Institute for
Artificial Intelligence (OFAI), Vienna, Austria.
All rights reserved.

Redistribution and use in source and binary forms, with or without
modification, are permitted provided that the following conditions are met:

1. Redistributions of source code must retain the above copyright notice, this
   list of conditions and the following disclaimer.
2. Redistributions in binary form must reproduce the above copyright notice,
   this list of conditions and the following disclaimer in the documentation
   and/or other materials provided with the distribution.

THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND
ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED
WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE
DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR
ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
(INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES;
LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND
ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT
(INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS
SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.


## Native model and chord citations

- Filip Korzeniowski and Gerhard Widmer, "Genre-Agnostic Key Classification with
  Convolutional Neural Networks", ISMIR2018.
- Filip Korzeniowski and Gerhard Widmer, "Feature Learning for Chord Recognition:
  The Deep Chroma Extractor", ISMIR2016.
- Sebastian Böck, Florian Krebs and Gerhard Widmer, "Joint Beat and Downbeat
  Tracking with Recurrent Neural Networks", ISMIR2016.

The FFT is the one unchanged MIT source owner; preprocessing/CRF reproduces the
BSD-2-Clause native package. Separate model/CRF license and provenance:
https://github.com/CPJKU/madmom_models/blob/7e3dc1b0cad499792767074d03c38b194b9b0a79/LICENSE
https://creativecommons.org/licenses/by-nc-sa/4.0/
No model file is relabeled BSD/MIT by its ONNX conversion.
