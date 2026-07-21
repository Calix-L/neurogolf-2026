#!/usr/bin/env python3
"""Compact task029's rectangle detector and GridSample coordinate geometry."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v173_followup" / "task029.onnx"
OUTPUT = Path(__file__).resolve().parent / "task029_compact_geometry.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "sq_row":
        node.input.append("half_const")
        node.output[0] = "half_sqrow"
        next(a for a in node.attribute if a.name == "equation").s = b"bchw,bchv,z->bc"
    elif output == "sq_col":
        node.input.append("half_const")
        node.output[0] = "half_sqcol"
        next(a for a in node.attribute if a.name == "equation").s = b"bchw,bcjw,z->bc"
    elif output in {"half_sqrow", "half_sqcol", "zh_f16", "zw_f16"}:
        continue
    elif output == "zh_tmp":
        node.input[1] = "row0_f16"
        node.output[0] = "zh_f16"
    elif output == "zw_tmp":
        node.input[1] = "col0_f16"
        node.output[0] = "zw_f16"
    elif output == "condR":
        nodes.extend(
            [
                onnx.helper.make_node("Mul", ["zh_f16", "k1_f16"], ["zh_norm_pre"]),
                onnx.helper.make_node("Sub", ["zh_norm_pre", "norm_safe_f16"], ["zh_norm"]),
            ]
        )
        node.input[0] = "iota_norm_f16_row"
        node.input[1] = "zh_norm"
    elif output == "condC":
        nodes.extend(
            [
                onnx.helper.make_node("Mul", ["zw_f16", "k1_f16"], ["zw_norm_pre"]),
                onnx.helper.make_node("Sub", ["zw_norm_pre", "norm_safe_f16"], ["zw_norm"]),
            ]
        )
        node.input[0] = "iota_norm_f16_col"
        node.input[1] = "zw_norm"
    elif output == "gy":
        node = onnx.helper.make_node(
            "Pad", ["Rn", "pad_before_last", "", "pad_axis_last"], ["gy"]
        )
    elif output == "gx":
        node = onnx.helper.make_node(
            "Pad", ["Cn", "pad_after_last", "", "pad_axis_last"], ["gx"]
        )
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)

remove = {"iota_f16_row", "iota_f16_col", "zeros_row_f16", "zeros_col_f16"}
kept = [item for item in model.graph.initializer if item.name not in remove]
kept.extend(
    [
        numpy_helper.from_array(np.array([1, 0], dtype=np.int64), "pad_before_last"),
        numpy_helper.from_array(np.array([0, 1], dtype=np.int64), "pad_after_last"),
        numpy_helper.from_array(np.array([3], dtype=np.int64), "pad_axis_last"),
    ]
)
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
