#!/usr/bin/env python3
"""Apply task338 dynamic OOG codes before padding the 23x24 workspace."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task338.onnx"
OUTPUT = Path(__file__).with_name("task338_inner_oog.onnx")


def node(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []
    for old in model.graph.node:
        out = old.output[0] if old.output else ""
        if out == "fill_u8":
            continue
        if out == "valid_cols":
            rebuilt.extend([
                node("Greater", ["size", "inner_grid24"], "inner_valid_cols"),
                node("Where", ["inner_valid_cols", "zero_u8", "s255_u8"], "inner_col_oog"),
                node("Slice", ["inner_col_oog", "inner_s0", "inner_s23", "inner_axis3"], "inner_row_vec"),
                node("Transpose", ["inner_row_vec"], "inner_row_oog", perm=[0, 1, 3, 2]),
                node("Max", ["interior_u8", "inner_row_oog", "inner_col_oog"], "inner_rcode"),
                node("Pad", ["inner_rcode", "pad18_pads_7_20", "s255_u8", "pad18_axes_7_21"], "rcode"),
            ])
            continue
        if out in {"col_oog", "row_oog", "rcode"}:
            continue
        rebuilt.append(old)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    kept = [x for x in model.graph.initializer if x.name != "col_grid30"]
    kept.extend([
        numpy_helper.from_array(np.arange(24, dtype=np.int8).reshape(1, 1, 1, 24), "inner_grid24"),
        numpy_helper.from_array(np.asarray([0], np.int64), "inner_s0"),
        numpy_helper.from_array(np.asarray([23], np.int64), "inner_s23"),
        numpy_helper.from_array(np.asarray([3], np.int64), "inner_axis3"),
    ])
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
