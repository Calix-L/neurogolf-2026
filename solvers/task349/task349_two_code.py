#!/usr/bin/env python3
"""Prototype task349 with two protected-size code channels."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v243_exact_rolling" / "task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_two_size_codes.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    old = {value.name: numpy_helper.to_array(value) for value in graph.initializer}

    first = np.zeros((2, 1, 1, 11), dtype=np.int8)
    first[0] = old["direct_protected_w__cropped_6"][0]
    first[1, 0, 0, 0] = -128
    first[1, 0, 0, 1:7] = 16
    first[1, 0, 0, 7:11] = [8, 4, 2, 1]
    first_bias = np.asarray([old["direct_protected_b"][0], -95], dtype=np.int32)

    old_halo = old["direct_ring_halo_w"]
    second = np.zeros((1, 2, 11, 20), dtype=np.int8)
    second[0, 0] = old_halo[0, 0]
    second[0, 1][old_halo[0, 1] == 1] = 10
    second[0, 1][old_halo[0, 1] == 126] = 126
    second[0, 1][old_halo[0, 2] == 126] = np.maximum(
        second[0, 1][old_halo[0, 2] == 126], 8)

    initializers: list[onnx.TensorProto] = []
    for value in graph.initializer:
        if value.name == "direct_protected_w__cropped_6":
            initializers.append(numpy_helper.from_array(first, value.name))
        elif value.name == "direct_protected_b":
            initializers.append(numpy_helper.from_array(first_bias, value.name))
        elif value.name == "direct_ring_halo_w":
            initializers.append(numpy_helper.from_array(second, value.name))
        else:
            initializers.append(deepcopy(value))

    rebuilt: list[onnx.NodeProto] = []
    changed = False
    for node in graph.node:
        output = node.output[0] if node.output else ""
        if output == "valid_row_f":
            rebuilt.append(helper.make_node(
                "ReduceMax", ["ch9_u8"], [output], axes=[3], keepdims=1,
                name=output,
            ))
            changed = True
            continue
        rebuilt.append(deepcopy(node))
    assert changed

    del graph.initializer[:]
    graph.initializer.extend(initializers)
    del graph.node[:]
    graph.node.extend(rebuilt)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)
    print("first1", first[1].reshape(-1).tolist())
    print("second unique/counts", np.unique(second[0, 1], return_counts=True))


if __name__ == "__main__":
    main()
