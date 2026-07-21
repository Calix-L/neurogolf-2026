#!/usr/bin/env python3
"""Prototype task349's cumulative three-channel size code as one channel."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v243_exact_rolling" / "task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_single_size_code.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    old = {value.name: numpy_helper.to_array(value) for value in graph.initializer}

    first = np.zeros((1, 1, 1, 11), dtype=np.int8)
    first[0, 0, 0, :3] = [-128, 127, 127]
    first[0, 0, 0, 3:11] = 1

    old_halo = old["direct_ring_halo_w"][0].astype(np.int32)
    cumulative = np.asarray([
        [1, 0, 0],
        [64, 0, 0],
        [126, 0, 0],
        [126, 0, 0],
        [126, 1, 0],
        [126, 64, 0],
        [126, 126, 0],
        [126, 126, 0],
        [126, 126, 1],
    ], dtype=np.int32)
    second = np.zeros((1, 1, 11, 20), dtype=np.int8)
    for row in range(11):
        for col in range(20):
            contributions = cumulative @ old_halo[:, row, col]
            hits = np.flatnonzero(contributions >= 126)
            if hits.size:
                minimum_code = int(hits[0] + 1)
                second[0, 0, row, col] = int(np.ceil(126 / minimum_code))

    initializers: list[onnx.TensorProto] = []
    for value in graph.initializer:
        if value.name == "direct_protected_w__cropped_6":
            initializers.append(numpy_helper.from_array(first, value.name))
        elif value.name == "direct_protected_b":
            initializers.append(numpy_helper.from_array(
                np.asarray([-253], dtype=np.int32), value.name))
        elif value.name == "direct_ring_halo_w":
            initializers.append(numpy_helper.from_array(second, value.name))
        else:
            initializers.append(deepcopy(value))

    del graph.initializer[:]
    graph.initializer.extend(initializers)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)
    print("first", first.reshape(-1).tolist())
    print("second unique/counts", np.unique(second, return_counts=True))


if __name__ == "__main__":
    main()
