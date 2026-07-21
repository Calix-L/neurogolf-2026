#!/usr/bin/env python3
"""Combine task367 packed extraction with the proven detector pair01 fusion."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v98/task367.onnx"
OUTPUT = HERE / "task367_packed_pair01.onnx"


def replace(graph, name, array):
    tensor = next(item for item in graph.initializer if item.name == name)
    tensor.CopyFrom(numpy_helper.from_array(array, name))


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    weights = numpy_helper.to_array(
        next(item for item in graph.initializer if item.name == "Wm"))
    biases = numpy_helper.to_array(
        next(item for item in graph.initializer if item.name == "Bm"))
    # Channels 0 and 1 are the symmetric vertical-edge detectors previously
    # proven safe to add with zero bias.  Keep corner channels 2 and 3 intact.
    fused_weights = np.concatenate([
        weights[2:4], weights[0:1] + weights[1:2]
    ], axis=0).astype(np.int8)
    fused_biases = np.concatenate([
        biases[2:4], np.array([0], np.int32)
    ]).astype(np.int32)
    replace(graph, "Wm", fused_weights)
    replace(graph, "Bm", fused_biases)
    replace(graph, "Wcol", np.ones((1, 3, 1, 1), np.int8))
    del graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    HERE.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
