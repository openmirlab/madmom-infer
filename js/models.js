/** Immutable published artifacts, independently verified before source pinning. */
export const PUBLICATION = Object.freeze({repo:'openmirlab/madmom-onnx', revision:'2a4fa648509169294a8a024cc1f21a18c4ca62d5'});
const asset = (file, sha256) => Object.freeze({url:`https://huggingface.co/${PUBLICATION.repo}/resolve/${PUBLICATION.revision}/${file}`,sha256});
export const MODELS = Object.freeze({
  key: Object.freeze({
    'key.onnx': asset('key.onnx','3d614fc6460cfca1c32ea77c2a8aa862351bef955a7dde93d7f01bbda6f9bca8'),
    'cnn-frontend.json': asset('cnn-frontend.json','89a2f85f48ca1456d493808ba31ed0ee0abd3c5927f720469dfa6f890e4cb121'),
  }),
  onsets: Object.freeze({
    'onset.onnx': asset('onset.onnx','4a122dff53d0e57a3e589382d920bebef9521b567cf80cbec43a69040232630e'),
    'cnn-frontend.json': asset('cnn-frontend.json','89a2f85f48ca1456d493808ba31ed0ee0abd3c5927f720469dfa6f890e4cb121'),
  }),
  chords: Object.freeze({
    'deep-chroma.onnx': asset('deep-chroma.onnx','23f2a055d6d906a857c47f3261936c347a22c645a20a616e6ddf745429d8235c'),
    'chords-frontend.json': asset('chords-frontend.json','f967654a4a731a037a645e5159809af7ade2f27b6d36d240567eabdb5903cb72'),
    'crf-layout.json': asset('crf-layout.json','9bc32ad0d308817d56e32546167d4e6d9d56dffae4b914161d506796418ebc73'),
    'crf-weights.f32': asset('crf-weights.f32','108d3149f933ea53123108d90b9516d6160d1db75ff5b9ac1707d5afb39c831b'),
  }),
  downbeats: Object.freeze({
    'downbeats.onnx': asset('downbeats.onnx','c26ceee949dfcd0d252f15824e97e1f5d2d7ed9b45427fea0b2db21a75698e8a'),
    'downbeats-frontend.json': asset('downbeats-frontend.json','abecc95fdeccfeea9d0f1bf652bae19da5c9fe54e81c16c677a15a32dd068917'),
    'dbn-config.json': asset('dbn-config.json','7c9685ce01b664a210777784b98ca92dc1522015348eb5c0063d54a1670cbf68'),
  }),
});
