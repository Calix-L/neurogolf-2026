#!/usr/bin/env python3
"""Exact task101 graph compaction: direct ArgMax and flat 3x3 offsets."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task101.onnx"
OUTPUT = Path(__file__).resolve().parent / "task101_direct_argmax_flatcoords.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []
    skip = {"5", "9", "bz", "bA", "bB", "ch", "ci", "cj"}
    for node in model.graph.node:
        out = node.output[0]
        if out in skip:
            continue
        if out == "6":
            rebuilt.extend([
                helper.make_node("ArgMax", ["4"], ["row_arg2"], axis=2, keepdims=0),
                helper.make_node("Reshape", ["row_arg2", "shape_one"], ["6"]),
            ])
        elif out == "aa":
            rebuilt.extend([
                helper.make_node("ArgMax", ["8"], ["col_arg2"], axis=2, keepdims=0),
                helper.make_node("Reshape", ["col_arg2", "shape_one"], ["aa"]),
            ])
        elif out == "bC":
            rebuilt.extend([
                helper.make_node("Mul", ["bw", "g"], ["flat_base_r1"]),
                helper.make_node("Add", ["flat_base_r1", "bx"], ["flat_base1"]),
                helper.make_node("Add", ["flat_base1", "flat_offsets9"], ["bC"]),
            ])
        elif out == "ck":
            rebuilt.extend([
                helper.make_node("Mul", ["ce", "g"], ["flat_base_r2"]),
                helper.make_node("Add", ["flat_base_r2", "cf"], ["flat_base2"]),
                helper.make_node("Add", ["flat_base2", "flat_offsets9"], ["ck"]),
            ])
        else:
            rebuilt.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    model.graph.initializer.extend([
        numpy_helper.from_array(np.array([1], np.int64), "shape_one"),
        numpy_helper.from_array(
            np.array([0, 1, 2, 20, 21, 22, 40, 41, 42], np.int32),
            "flat_offsets9",
        ),
    ])
    stale = skip | {"6", "aa", "bC", "ck"}
    kept_vi = [value for value in model.graph.value_info if value.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
