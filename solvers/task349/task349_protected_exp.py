#!/usr/bin/env python3
"""Build a gap-protected 3+2 exponential radius encoding for task349."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v243_exact_rolling" / "task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_protected_exp.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    old = {value.name: numpy_helper.to_array(value) for value in graph.initializer}

    detector = np.zeros((2, 1, 1, 11), dtype=np.int8)
    detector[0, 0, 0] = [-128, 127, 127, 32, 32, 8, 8, -128, -128, 0, 0]
    detector[1, 0, 0] = [-128, 127, 127, 127, 127, 127, 127, 127, 127, 32, 32]
    detector_bias = np.asarray([-253, 1 - 8 * 127], dtype=np.int32)
    halo = np.zeros((1, 2, 11, 20), dtype=np.int8)

    replacements = {
        "direct_protected_w__cropped_6": detector,
        "direct_protected_b": detector_bias,
        "direct_ring_halo_w": halo,
    }
    initializers = [
        numpy_helper.from_array(replacements[value.name], value.name)
        if value.name in replacements else deepcopy(value)
        for value in graph.initializer
    ]
    nodes = []
    for node in graph.node:
        if node.output == ["valid_row_f"]:
            nodes.append(helper.make_node(
                "ReduceMax", ["ch9_u8"], ["valid_row_f"], axes=[3], keepdims=1,
                name="valid_row_f",
            ))
        else:
            nodes.append(deepcopy(node))
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
