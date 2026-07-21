#!/usr/bin/env python3
"""Strict task205 locator using six consecutive high-adjacency rows/columns."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v87/task205.onnx"
OUT = Path(__file__).resolve().parent / "task205_adjacency_prefix.onnx"


def locator(prefix, equation, output):
    strong = f"{prefix}_strong"
    start2 = f"{prefix}_start2"
    return [
        helper.make_node(
            "Einsum", ["input", "input", "box_sel", "adj30"], [f"{prefix}_adj"],
            equation=equation,
        ),
        helper.make_node("Greater", [f"{prefix}_adj", "adj_thr"], [strong]),
        helper.make_node("Cast", [strong], [f"{prefix}_strong_f"], to=TensorProto.FLOAT),
        helper.make_node(
            "AveragePool", [f"{prefix}_strong_f"], [f"{prefix}_pool"],
            kernel_shape=[6], strides=[1],
        ),
        helper.make_node(
            "ArgMax", [f"{prefix}_pool"], [start2], axis=2, keepdims=0,
        ),
        helper.make_node("Add", [start2, "ten_i64"], [f"{prefix}_end"]),
        helper.make_node("GreaterOrEqual", ["idx30_i64", start2], [f"{prefix}_ge"]),
        helper.make_node("Less", ["idx30_i64", f"{prefix}_end"], [f"{prefix}_lt"]),
        helper.make_node("And", [f"{prefix}_ge", f"{prefix}_lt"], [f"{prefix}_window"]),
        helper.make_node("Not", [strong], [f"{prefix}_not"]),
        helper.make_node(
            "And", [f"{prefix}_window", f"{prefix}_not"], [f"{prefix}_block"]
        ),
        helper.make_node(
            "Cast", [f"{prefix}_block"], [f"{prefix}_not_i"], to=TensorProto.INT32,
        ),
        helper.make_node(
            "CumSum", [f"{prefix}_not_i", "axis2_scalar"], [f"{prefix}_cum"],
        ),
        helper.make_node("Equal", [f"{prefix}_cum", "zero_i32"], [f"{prefix}_pre3"]),
        helper.make_node(
            "And", [f"{prefix}_window", f"{prefix}_pre3"], [f"{prefix}_pre"]
        ),
        helper.make_node(
            "Squeeze", [f"{prefix}_pre"], [f"{prefix}_pre2"], axes=[1],
        ),
        helper.make_node("Cast", [f"{prefix}_pre2"], [output], to=TensorProto.FLOAT),
    ]


def main():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    # Keep robust box-color selection (0..4), replace both iterative projection
    # locators (5..21), and retain the verified rendering tail (22..86).
    replacement = [
        helper.make_node("Unsqueeze", ["safe_name_10_co"], ["box_sel"], axes=[0, 1]),
        helper.make_node(
            "Constant", [], ["adj30"],
            sparse_value=helper.make_sparse_tensor(
                numpy_helper.from_array(np.ones(29, np.float32), name="adj_values_205"),
                numpy_helper.from_array(
                    np.asarray([[i, i + 1] for i in range(29)], np.int64),
                    name="adj_indices_205",
                ),
                [30, 30],
            ),
        ),
    ]
    # Row evidence counts horizontal same-color neighbor pairs; column evidence
    # counts vertical pairs.  Even a 6-wide/tall box with a marker interruption
    # retains three pairs, while the six-consecutive gate rejects random noise.
    replacement += locator("row", "nkrc,nkrd,nxk,cd->nxr", "safe_name_20")
    replacement += locator("col", "nkrc,nksc,nxk,rs->nxc", "safe_name_25")
    del model.graph.node[:]
    # old[5] is the cast that creates safe_name_10_co required above.
    model.graph.node.extend(old[:6] + replacement + old[22:])
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(2.5, np.float32), name="adj_thr"),
        numpy_helper.from_array(np.asarray([10], np.int64), name="ten_i64"),
        numpy_helper.from_array(
            np.arange(30, dtype=np.int64).reshape(1, 1, 30), name="idx30_i64"
        ),
        numpy_helper.from_array(np.asarray([20], np.int64), name="twenty_i64"),
        numpy_helper.from_array(np.asarray([2], np.int64), name="axis2_i64"),
        numpy_helper.from_array(np.asarray(2, np.int64), name="axis2_scalar"),
        numpy_helper.from_array(np.asarray([1], np.int64), name="axis1_i64"),
        numpy_helper.from_array(np.asarray([0], np.int64), name="zero_i64"),
        numpy_helper.from_array(np.asarray(0, np.int32), name="zero_i32"),
    ])
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
