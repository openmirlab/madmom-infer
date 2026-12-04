"""Exporter refusal preserves an existing full asset directory.

Reads: the tool's dependency-free staging and actual numeric/discrete gate.
"""

import importlib.util
from pathlib import Path
import numpy as np
import pytest

PATH = Path(__file__).resolve().parents[1] / "tools/export_onnx.py"
SPEC = importlib.util.spec_from_file_location("madmom_export_tool", PATH)
tool = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(tool)


def test_actual_numeric_failure_preserves_prior_bundle(tmp_path):
    output = tmp_path / "artifacts"
    output.mkdir()
    (output / "model.onnx").write_bytes(b"original-model")
    (output / "frontend.json").write_text("original-frontend")
    before = {p.name: p.read_bytes() for p in output.iterdir()}

    def build(stage):
        (stage / "model.onnx").write_bytes(b"candidate-model")
        (stage / "frontend.json").write_text("candidate-frontend")

    def verify(stage):
        tool.check_comparison(
            np.array([0.8, 0.2], np.float32),
            np.array([0.7, 0.3], np.float32),
            ["C:maj"],
            ["C:maj"],
        )

    with pytest.raises(ValueError, match="comparison failed"):
        tool.staged_bundle(output, build, verify)
    assert {p.name: p.read_bytes() for p in output.iterdir()} == before
    assert not list(tmp_path.glob(".artifacts-*"))


def test_discrete_failure_is_not_hidden_by_equal_probabilities():
    x = np.array([0.2, 0.8], np.float32)
    with pytest.raises(ValueError, match="comparison failed"):
        tool.check_comparison(x, x, ["C:maj"], ["D:maj"])


def test_success_promotes_the_complete_set(tmp_path):
    output = tmp_path / "artifacts"
    output.mkdir()
    (output / "stale").write_text("stale")

    def build(stage):
        (stage / "model.onnx").write_bytes(b"model")
        (stage / "frontend.json").write_text("{}")

    tool.staged_bundle(output, build, lambda _: True)
    assert sorted(p.name for p in output.iterdir()) == ["frontend.json", "model.onnx"]
