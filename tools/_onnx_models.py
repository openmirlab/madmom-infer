"""Tool-only ONNX model mapping and deterministic DSP assets.

Reads: native madmom processors/checkpoint resolver; Torch is imported only by tools.
The independent verification reference is never constructed through these mappings.
"""

import json
import numpy as np
import torch
import onnx
from onnx import helper, numpy_helper, TensorProto
from madmom_infer.features.key import CNNKeyRecognitionProcessor
from madmom_infer.features.onsets import CNNOnsetProcessor
from madmom_infer.audio.chroma import DeepChromaProcessor
from madmom_infer.features.chords import DeepChromaChordRecognitionProcessor
from madmom_infer.features.downbeats import (
    RNNDownBeatProcessor,
    DBNDownBeatTrackingProcessor,
)
from madmom_infer.audio.signal import Signal
from madmom_infer.torch.ml.nn import to_torch


def keyfeatures(proc, a):
    data = a
    for p in proc.processors[:5]:
        data = p(data)
    return np.asarray(data, dtype=np.float32)


def onsetfeatures(proc, a):
    pre = proc.processors[0]
    data = pre.processors[0](a)
    specs = [branch(data) for branch in pre.processors[1].processors]
    return np.dstack(specs).astype(np.float32)


class KeyExport(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.net = to_torch(p.processors[5])

    def forward(self, features):
        return torch.softmax(self.net(features).reshape(1, 24), dim=1)


class OnsetExport(torch.nn.Module):
    def __init__(self, p):
        super().__init__()
        self.net = to_torch(p.processors[1])
        m = self.net.layer_modules
        self.layers = torch.nn.ModuleList(list(m[:5]))
        # Native StrideLayer flattens 7 x 8 x 20 windows; preserve exactly as Conv1d.
        w = (
            m[6]
            .weights.detach()
            .T.contiguous()
            .reshape(256, 7, 8, 20)
            .permute(0, 2, 3, 1)
            .reshape(256, 160, 7)
        )
        self.register_buffer("w0", w)
        self.register_buffer("b0", m[6].bias.detach())
        self.register_buffer("w1", m[7].weights.detach().T.unsqueeze(-1))
        self.register_buffer("b1", m[7].bias.detach())

    def forward(self, features):
        x = torch.cat(
            (features[:1].repeat(7, 1, 1), features, features[-1:].repeat(7, 1, 1)),
            dim=0,
        ).unsqueeze(0)
        for layer in self.layers:
            x = layer(x)
        x = x.permute(0, 2, 3, 1).reshape(1, 160, -1)
        x = torch.sigmoid(torch.nn.functional.conv1d(x, self.w0, self.b0))
        return torch.sigmoid(torch.nn.functional.conv1d(x, self.w1, self.b1)).reshape(
            -1
        )


def export_cnn(kind, output):
    processor = CNNKeyRecognitionProcessor() if kind == "key" else CNNOnsetProcessor()
    model = (KeyExport(processor) if kind == "key" else OnsetExport(processor)).eval()
    example = torch.randn(30, 105) if kind == "key" else torch.randn(600, 80, 3)
    names = ["probs"] if kind == "key" else ["activations"]
    axes = {"features": {0: "frames"}}
    if kind != "key":
        axes["activations"] = {0: "frames"}
    with torch.no_grad():
        torch.onnx.export(
            model,
            (example,),
            str(output),
            opset_version=17,
            dynamo=False,
            input_names=["features"],
            output_names=names,
            dynamic_axes=axes,
        )


def export_chords(output):
    p = DeepChromaProcessor()
    net = p.processors[-1].processors[0].processors[0]
    nodes = []
    inits = []
    inp = "features"
    for i, layer in enumerate(net.layers):
        w, b = f"w{i}", f"b{i}"
        z, y = f"z{i}", f"y{i}"
        inits.extend(
            [
                numpy_helper.from_array(np.asarray(layer.weights, dtype=np.float32), w),
                numpy_helper.from_array(np.asarray(layer.bias, dtype=np.float32), b),
            ]
        )
        nodes.extend(
            [
                helper.make_node("MatMul", [inp, w], [z]),
                helper.make_node("Add", [z, b], [z + "b"]),
                helper.make_node(
                    "Relu" if layer.activation_fn.__name__ == "relu" else "Sigmoid",
                    [z + "b"],
                    [y],
                ),
            ]
        )
        inp = y
    nodes.append(helper.make_node("Identity", [inp], ["chroma"]))
    g = helper.make_graph(
        nodes,
        "madmom_deep_chroma",
        [
            helper.make_tensor_value_info(
                "features", TensorProto.FLOAT, ["frames", 1575]
            )
        ],
        [helper.make_tensor_value_info("chroma", TensorProto.FLOAT, ["frames", 12])],
        inits,
    )
    m = helper.make_model(
        g,
        opset_imports=[helper.make_opsetid("", 17)],
        producer_name="madmom-noncommercial-feasibility",
    )
    m.ir_version = 8
    onnx.checker.check_model(m)
    onnx.save(m, output)


def export_downbeats(output):
    from onnx import helper as h, numpy_helper as nh, TensorProto as T

    proc = RNNDownBeatProcessor()
    nets = proc.processors[1].processors[0].processors
    nodes = []
    inits = []

    def const(name, a):
        inits.append(nh.from_array(np.asarray(a), name))
        return name

    axes = const("batch_axis", np.array([1], np.int64))
    shape = const("shape50", np.array([-1, 50], np.int64))
    outs = []
    for ni, net in enumerate(nets):
        x = "features"
        for li, layer in enumerate(net.layers):
            prefix = f"n{ni}_l{li}"
            if hasattr(layer, "fwd_layer"):
                pairs = [layer.fwd_layer, layer.bwd_layer]
                W = []
                R = []
                B = []
                P = []
                ih = []
                ic = []
                for lstm in pairs:
                    gates = [
                        lstm.input_gate,
                        lstm.output_gate,
                        lstm.forget_gate,
                        lstm.cell,
                    ]
                    W.append(np.concatenate([g.weights.T for g in gates]))
                    R.append(np.concatenate([g.recurrent_weights.T for g in gates]))
                    B.append(
                        np.concatenate(
                            [
                                np.concatenate([g.bias for g in gates]),
                                np.zeros(100, np.float32),
                            ]
                        )
                    )
                    P.append(np.concatenate([g.peephole_weights for g in gates[:3]]))
                    ih.append(lstm.init)
                    ic.append(lstm.cell_init)
                params = [
                    const(prefix + s, np.asarray(v, np.float32))
                    for s, v in [
                        ("_W", W),
                        ("_R", R),
                        ("_B", B),
                        ("_h", np.array(ih)[:, None, :]),
                        ("_c", np.array(ic)[:, None, :]),
                        ("_P", P),
                    ]
                ]
                Wn, Rn, Bn, hn, cn, Pn = params
                nodes.append(h.make_node("Unsqueeze", [x, axes], [prefix + "_X"]))
                nodes.append(
                    h.make_node(
                        "LSTM",
                        [prefix + "_X", Wn, Rn, Bn, "", hn, cn, Pn],
                        [prefix + "_Y"],
                        hidden_size=25,
                        direction="bidirectional",
                    )
                )
                nodes.append(
                    h.make_node(
                        "Transpose", [prefix + "_Y"], [prefix + "_T"], perm=[0, 2, 1, 3]
                    )
                )
                nodes.append(
                    h.make_node("Reshape", [prefix + "_T", shape], [prefix + "_out"])
                )
            else:
                wn = const(prefix + "_W", layer.weights)
                bn = const(prefix + "_B", layer.bias)
                nodes.extend(
                    [
                        h.make_node("MatMul", [x, wn], [prefix + "_mm"]),
                        h.make_node("Add", [prefix + "_mm", bn], [prefix + "_pre"]),
                        h.make_node(
                            "Softmax", [prefix + "_pre"], [prefix + "_out"], axis=1
                        ),
                    ]
                )
            x = prefix + "_out"
        outs.append(x)
    # Preserve native sequential float32 averaging, without reordering reductions.
    x = outs[0]
    for i, out in enumerate(outs[1:]):
        nodes.append(h.make_node("Add", [x, out], [f"sum{i}"]))
        x = f"sum{i}"
    const("eight", np.asarray(8, np.float32))
    nodes.append(h.make_node("Div", [x, "eight"], ["mean"]))
    const("cols", np.array([1, 2], np.int64))
    nodes.append(h.make_node("Gather", ["mean", "cols"], ["activations"], axis=1))
    g = h.make_graph(
        nodes,
        "madmom-eight-blstm",
        [h.make_tensor_value_info("features", T.FLOAT, ["frames", 314])],
        [h.make_tensor_value_info("activations", T.FLOAT, ["frames", 2])],
        inits,
    )
    model = h.make_model(
        g,
        opset_imports=[h.make_opsetid("", 17)],
        ir_version=9,
        producer_name="disposable-madmom-probe",
    )
    onnx.checker.check_model(model)
    onnx.save(model, output)


def write_json(path, value):
    path.write_text(json.dumps(value, separators=(",", ":"), allow_nan=False))


def export_assets(output, tasks):
    seed = Signal(np.zeros(6 * 44100, np.float32), sample_rate=44100)
    if any(t in tasks for t in ("key", "onsets")):
        key = CNNKeyRecognitionProcessor(backend="numpy")
        onset = CNNOnsetProcessor(backend="numpy")
        keyfeatures(key, seed)
        onsetfeatures(onset, seed)

        def asset_chain(chain, n, fps, log, add):
            bank = (
                np.asarray(chain[2].filterbank)
                if len(chain) == 4
                else np.asarray(chain[3].filterbank)
            )
            stft = chain[1] if len(chain) == 4 else chain[2]
            return {
                "n_fft": n,
                "fps": fps,
                "window": np.asarray(stft.fft_window).tolist(),
                "filters": [
                    [[int(k), float(bank[k, j])] for k in np.flatnonzero(bank[:, j])]
                    for j in range(bank.shape[1])
                ],
                "log": log,
                "add": add,
            }

        write_json(
            output / "cnn-frontend.json",
            {
                "sample_rate": 44100,
                "key": asset_chain(key.processors[:5], 8192, 5, "log10", 1),
                "onset": [
                    asset_chain(b.processors, n, 100, "ln", float(np.spacing(1)))
                    for b, n in zip(
                        onset.processors[0].processors[1].processors, [2048, 1024, 4096]
                    )
                ],
            },
        )
    if "chords" in tasks:
        processor = DeepChromaProcessor(backend="numpy")
        value = seed
        stages = []
        for stage in processor.processors[:-1]:
            value = stage(value)
            stages.append(value)
        bank = np.asarray(stages[3].filterbank)
        window = np.asarray(stages[2].fft_window)
        write_json(
            output / "chords-frontend.json",
            {
                "frame_size": 8192,
                "hop": 4410,
                "sample_rate": 44100,
                "fps": 10,
                "context": 15,
                "bins": bank.shape[1],
                "window": window.tolist(),
                "filterbank": [
                    [[int(k), float(bank[k, j])] for k in np.flatnonzero(bank[:, j])]
                    for j in range(bank.shape[1])
                ],
            },
        )
        crf = DeepChromaChordRecognitionProcessor().processors[0]
        layout = {}
        parts = []
        offset = 0
        for k in ("A", "tau", "c", "pi", "W"):
            a = np.asarray(getattr(crf, k), dtype="<f4")
            parts.append(a.reshape(-1))
            layout[k] = {"offset": offset, "shape": list(a.shape), "count": a.size}
            offset += a.size
        np.concatenate(parts).astype("<f4").tofile(output / "crf-weights.f32")
        write_json(output / "crf-layout.json", layout)
    if "downbeats" in tasks:
        processor = RNNDownBeatProcessor(backend="numpy")
        processor.processors[0](seed)
        assets = []
        for branch in processor.processors[0].processors[1].processors:
            frames, stft, filt, spec, diff = branch.processors
            bank = np.asarray(filt.filterbank)
            assets.append(
                {
                    "n": frames.frame_size,
                    "window": stft.fft_window.tolist(),
                    "diff_frames": diff.diff_frames,
                    "filters": [
                        [
                            [int(i), float(bank[i, j])]
                            for i in np.flatnonzero(bank[:, j])
                        ]
                        for j in range(bank.shape[1])
                    ],
                }
            )
        write_json(output / "downbeats-frontend.json", assets)
        dec = DBNDownBeatTrackingProcessor([3, 4], fps=100)
        write_json(
            output / "dbn-config.json",
            {
                "intervals": np.unique(
                    dec.hmms[0].transition_model.state_space.state_intervals
                )
                .astype(int)
                .tolist(),
                "fps": 100,
                "beats_per_bar": [3, 4],
            },
        )
