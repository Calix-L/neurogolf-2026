#!/usr/bin/env python3
"""Exploit task009's generator bound of at most four content colours."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task009.onnx"
OUTPUT = Path(__file__).resolve().parent / "task009_top4_onehot.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old_nodes = list(model.graph.node)

    prefix = [old_nodes[0], old_nodes[1]]
    current = "cgrid_u8"
    maxima = []
    for index in range(4):
        maximum = f"top{index + 1}"
        prefix.append(helper.make_node("ReduceMax", [current, "logical_axes"], [maximum],
                                       keepdims=0))
        maxima.append(maximum)
        if index != 3:
            equal = f"top_eq{index + 1}"
            remainder = f"top_rem{index + 1}"
            prefix.append(helper.make_node("Equal", [current, maximum], [equal]))
            prefix.append(helper.make_node("Where", [equal, "zero_u8", current], [remainder]))
            current = remainder

    prefix += [
        helper.make_node("Concat", maxima, ["selected14"], axis=1),
        helper.make_node("Reshape", ["selected14", "shape4"], ["selected4"]),
        helper.make_node("Reshape", ["selected4", "shape5"], ["selected5"]),
        helper.make_node("Equal", ["cgrid_u8", "selected5"], ["onehot4_b"]),
        helper.make_node("Cast", ["onehot4_b"], ["onehot16"], to=TensorProto.FLOAT16),
        helper.make_node("Cast", ["selected4"], ["selected16"], to=TensorProto.FLOAT16),
    ]

    h = helper.make_node("Einsum", ["onehot16", "onehot16", "selected16", "sepA", "sepA"],
                         ["h_between"], equation="nkcya,nkcyb,c,ax,xb->nkyx")
    v = helper.make_node("Einsum", ["onehot16", "onehot16", "selected16", "sepA", "sepA"],
                         ["v_between"], equation="nkcax,nkcbx,c,ay,yb->nkyx")
    rebuilt = prefix + [h, v] + old_nodes[7:]
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    remove = {"cv16", "one_u8", "depth9", "onehot_values"}
    kept = [x for x in model.graph.initializer if x.name not in remove]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "logical_axes"),
        numpy_helper.from_array(np.array(0, dtype=np.uint8), "zero_u8"),
        numpy_helper.from_array(np.array([4], dtype=np.int64), "shape4"),
        numpy_helper.from_array(np.array([1, 1, 4, 1, 1], dtype=np.int64), "shape5"),
    ])

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
