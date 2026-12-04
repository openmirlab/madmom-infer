"""Export verified noncommercial madmom browser artifacts as one staged bundle.

Reads: _onnx_models.py and independently constructed native NumPy processors.
ONNX/ORT/Torch/soundfile are tool dependencies; Python runtime remains unchanged.
"""

from pathlib import Path
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import urllib.request

TASKS = ("key", "onsets", "chords", "downbeats")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_comparison(reference, actual, expected, decoded):
    """Reject numeric or native discrete differences; never change the reference."""
    import numpy as np

    if reference.shape != actual.shape or not np.isfinite(actual).all():
        raise ValueError("ONNX returned an invalid shape or nonfinite values")
    error = float(np.max(np.abs(reference - actual)))
    if error > 1e-4 or expected != decoded:
        raise ValueError(
            f"Native comparison failed: error={error:.9g}, "
            f"discrete_equal={expected == decoded}"
        )
    peak = float(np.max(np.abs(reference)))
    return {
        "max_abs": error,
        "reference_peak": peak,
        "error_relative_to_peak": error / peak if peak else None,
        "discrete_equal": True,
    }


def staged_bundle(destination, build, verify):
    """Verify a complete sibling directory before replacing an existing bundle."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="." + destination.name + "-", dir=destination.parent
    ) as temporary:
        stage = Path(temporary) / "bundle"
        stage.mkdir()
        build(stage)
        result = verify(stage)
        backup = Path(temporary) / "previous"
        moved = False
        try:
            if destination.exists():
                os.replace(destination, backup)
                moved = True
            os.replace(stage, destination)
        except BaseException:
            if moved and not destination.exists():
                os.replace(backup, destination)
            raise
    return result


def native_tasks():
    from madmom_infer.features.key import (
        CNNKeyRecognitionProcessor,
        key_prediction_to_label,
    )
    from madmom_infer.features.onsets import (
        CNNOnsetProcessor,
        OnsetPeakPickingProcessor,
    )
    from madmom_infer.audio.chroma import DeepChromaProcessor
    from madmom_infer.features.chords import DeepChromaChordRecognitionProcessor
    from madmom_infer.features.downbeats import (
        RNNDownBeatProcessor,
        DBNDownBeatTrackingProcessor,
    )

    key = CNNKeyRecognitionProcessor(backend="numpy")
    onset = CNNOnsetProcessor(backend="numpy")
    chroma = DeepChromaProcessor(backend="numpy")
    downbeat = RNNDownBeatProcessor(backend="numpy")

    def chord_list(values):
        return [[float(x["start"]), float(x["end"]), str(x["label"])] for x in values]

    return {
        "key": (key, lambda x: key_prediction_to_label(x)),
        "onsets": (onset, lambda x: OnsetPeakPickingProcessor()(x).tolist()),
        "chords": (
            chroma,
            lambda x: chord_list(DeepChromaChordRecognitionProcessor()(x)),
        ),
        "downbeats": (
            downbeat,
            lambda x: DBNDownBeatTrackingProcessor([3, 4], fps=100)(x).tolist(),
        ),
    }


SOURCES = (
    (
        "orchestra",
        "Hungarian_Dance_number_5_-_Allegro_in_F_sharp_minor_(string_orchestra).hq.ogg",
        "8e93ff0182a93168b15346c497b164cb49d2a97bf1e987a1149ea579e914532e",
    ),
    (
        "song",
        "Karissa_Hobbs_-_Lets_Go_Fishin.ogg",
        "27b3667c396c1831511aa3c415fcf582b6e8be560cafb844c5b67b76b72c1cb3",
    ),
)


def fixtures(cache, quick=False, audio_paths=()):
    import numpy as np
    import soundfile as sf
    from scipy.signal import resample_poly

    def load(path):
        audio, sr = sf.read(path, dtype="float32", always_2d=True)
        audio = audio.mean(axis=1)
        if sr != 44100:
            gcd = math.gcd(sr, 44100)
            audio = resample_poly(audio, 44100 // gcd, sr // gcd).astype(np.float32)
        return np.ascontiguousarray(audio, dtype=np.float32)

    tracks = {}
    for name, filename, digest in SOURCES:
        path = cache / filename
        if not path.exists():
            cache.mkdir(parents=True, exist_ok=True)
            with urllib.request.urlopen(
                "https://librosa.org/data/audio/" + filename
            ) as response:
                data = response.read()
            if hashlib.sha256(data).hexdigest() != digest:
                raise ValueError("Fixture download hash mismatch")
            path.write_bytes(data)
        if sha(path) != digest:
            raise ValueError("Fixture source bytes changed: " + filename)
        tracks[name] = load(path)
    result = [
        (f"{name}-{n}s", audio[: n * 44100])
        for name, audio in tracks.items()
        for n in ((6,) if quick else (6, 12, 36))
    ]
    song = tracks["song"]
    result += [
        ("silence-6s", np.zeros(6 * 44100, np.float32)),
        ("song-tail-8s", np.r_[song[: 6 * 44100], np.zeros(2 * 44100, np.float32)]),
        ("song-6.013s", song[: round(6.013 * 44100)]),
        ("song-quiet-6s", song[: 6 * 44100] * np.float32(1e-5)),
    ]
    if not quick:
        result.append(("song-repeat-300s", np.resize(song[: 36 * 44100], 300 * 44100)))
    result.extend((str(path), load(path)) for path in audio_paths)
    return result


def export(destination, tasks=TASKS, cache=None, quick=False, audio_paths=()):
    import numpy as np
    import torch
    import onnx
    import onnxruntime as ort
    from _onnx_models import (
        export_cnn,
        export_chords,
        export_downbeats,
        export_assets,
        keyfeatures,
        onsetfeatures,
    )
    from madmom_infer.audio.signal import Signal
    from madmom_infer import models

    torch.set_num_threads(4)
    torch.manual_seed(0)
    cache = Path(cache or Path.home() / ".cache/librosa")
    samples = fixtures(cache, quick, audio_paths)
    names = {
        "key": "key.onnx",
        "onsets": "onset.onnx",
        "chords": "deep-chroma.onnx",
        "downbeats": "downbeats.onnx",
    }
    checkpoint_files = {
        "key": models.key_cnn,
        "onsets": models.onsets_cnn,
        "chords": lambda: models.chroma_dnn() + models.chords_dccrf(),
        "downbeats": models.downbeats_blstm,
    }
    receipt = {
        "tasks": list(tasks),
        "source_commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "reference": "independently loaded unpatched native NumPy processors",
        "quick": quick,
        "versions": {
            "python": sys.version,
            "numpy": np.__version__,
            "torch": torch.__version__,
            "onnx": onnx.__version__,
            "onnxruntime": ort.__version__,
        },
        "gate": {"max_abs": 1e-4, "exact_native_discrete_outputs": True},
        "checkpoints": [],
        "fixtures": [],
    }
    for task in tasks:
        receipt["checkpoints"].extend(
            {
                "file": "/".join(Path(p).parts[-3:]),
                "bytes": Path(p).stat().st_size,
                "sha256": sha(p),
            }
            for p in checkpoint_files[task]()
        )

    def build(stage):
        for task in tasks:
            path = stage / names[task]
            if task in ("key", "onsets"):
                export_cnn("key" if task == "key" else "onset", path)
            elif task == "chords":
                export_chords(path)
            else:
                export_downbeats(path)
            onnx.checker.check_model(str(path))
        export_assets(stage, tasks)

    def verify(stage):
        # Construct fresh native processors after export; converted models are not gold.
        native = native_tasks()
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        sessions = {
            task: ort.InferenceSession(
                str(stage / names[task]), opts, providers=["CPUExecutionProvider"]
            )
            for task in tasks
        }
        for name, audio in samples:
            row = {
                "name": name,
                "samples": len(audio),
                "pcm_sha256": hashlib.sha256(audio.astype("<f4").tobytes()).hexdigest(),
                "tasks": {},
            }
            signal = Signal(audio, sample_rate=44100)
            for task in tasks:
                # The original selected downbeat fixture set omitted the quiet control.
                if task == "downbeats" and name == "song-quiet-6s":
                    continue
                processor, decoder = native[task]
                reference = np.asarray(processor(signal), dtype=np.float32)
                if task == "key":
                    features = keyfeatures(processor, signal)
                elif task == "onsets":
                    features = onsetfeatures(processor, signal)
                elif task == "chords":
                    value = signal
                    for pre in processor.processors[:-1]:
                        value = pre(value)
                    features = np.asarray(value, dtype=np.float32)
                else:
                    features = np.asarray(
                        processor.processors[0](signal), dtype=np.float32
                    )
                actual = sessions[task].run(None, {"features": features})[0]
                if task == "key":
                    actual = actual.reshape(reference.shape)
                row["tasks"][task] = check_comparison(
                    reference, actual, decoder(reference), decoder(actual)
                )
                row["tasks"][task]["shape"] = list(actual.shape)
            receipt["fixtures"].append(row)
            print(name, {t: x["max_abs"] for t, x in row["tasks"].items()}, flush=True)
        receipt["files"] = {
            p.name: {"bytes": p.stat().st_size, "sha256": sha(p)}
            for p in sorted(stage.iterdir())
            if p.is_file()
        }
        (stage / "verification.json").write_text(
            json.dumps(receipt, indent=2, allow_nan=False)
        )
        return receipt

    return staged_bundle(destination, build, verify)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "output",
        type=Path,
        help="Destination directory, atomically promoted after all selected gates",
    )
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=list(TASKS))
    parser.add_argument("--fixture-cache", type=Path)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Developer smoke subset; not a full publication receipt",
    )
    parser.add_argument(
        "audio", nargs="*", type=Path, help="Additional audio adds verification gates"
    )
    args = parser.parse_args()
    export(
        args.output,
        tuple(dict.fromkeys(args.tasks)),
        args.fixture_cache,
        args.quick,
        args.audio,
    )


if __name__ == "__main__":
    main()
