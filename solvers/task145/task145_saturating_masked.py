#!/usr/bin/env python3
"""Build an exact UINT8 area ranker for task145.

Legal task145 regions are disjoint subsets of a canvas with at most 400
cells.  If width + height >= 31 (with both dimensions <= 20), its area is at
least 220 and the remaining canvas has at most 180 cells.  Such a region is
therefore the unique maximum and may safely be saturated to 255.  Every other
area is at most 225, so its UINT8 product is exact.  This deliberately
saturates a small superset of the true arithmetic-overflow cases while
preserving every minimum/maximum identity.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT_V1 = Path(__file__).resolve().parent / "task145_saturating_exact.onnx"
OUT_V2 = Path(__file__).resolve().parent / "task145_saturating_exact_v2.onnx"


def build(suffix_bool: bool) -> onnx.ModelProto:
    model = onnx.load(ROOT / "tmp_v120" / "task145.onnx")
    nodes = []
    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output == "neg_width":
            nodes.append(helper.make_node("Sub", ["twenty_u8", "lr_sum_u8"], ["width_u8"]))
        elif output == "neg_height":
            nodes.append(helper.make_node("Sub", ["twenty_u8", "ud_sum_u8"], ["height_u8"]))
        elif output == "area":
            nodes.extend([
                helper.make_node("Mul", ["width_u8", "height_u8"], ["area_wrapped_u8"]),
                # For black cells lr_sum = 20-width and ud_sum = 20-height.
                # A blue divider contributes 21 on at least one axis, so the
                # same comparison cannot accidentally saturate divider cells.
                helper.make_node("Add", ["lr_sum_u8", "ud_sum_u8"], ["dimension_complement_sum"]),
                helper.make_node("Less", ["dimension_complement_sum", "ten_u8"], ["large_region"]),
                helper.make_node(
                    "Where", ["large_region", "max_u8", "area_wrapped_u8"], ["area"]
                ),
            ])
        elif suffix_bool and output == "row_inside_f":
            nodes.extend([
                helper.make_node("ReduceMax", ["z_bool", "axis_width"], ["row_any"], keepdims=1),
                helper.make_node("Cast", ["row_any"], ["row_any_u8"], to=onnx.TensorProto.UINT8),
                helper.make_node(
                    "MaxPool", ["row_any_u8"], ["row_inside_u8"],
                    kernel_shape=[20, 1], pads=[0, 0, 19, 0], strides=[1, 1],
                ),
            ])
        elif suffix_bool and output == "col_inside_f":
            nodes.extend([
                helper.make_node("ReduceMax", ["z_bool", "axis_height"], ["col_any"], keepdims=1),
                helper.make_node("Cast", ["col_any"], ["col_any_u8"], to=onnx.TensorProto.UINT8),
                helper.make_node(
                    "MaxPool", ["col_any_u8"], ["col_inside_u8"],
                    kernel_shape=[1, 20], pads=[0, 0, 0, 19], strides=[1, 1],
                ),
            ])
        elif suffix_bool and output == "row_inside":
            node.input[:] = ["row_inside_u8"]
            nodes.append(node)
        elif suffix_bool and output == "col_inside":
            node.input[:] = ["col_inside_u8"]
            nodes.append(node)
        else:
            nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.append(numpy_helper.from_array(np.array(255, np.uint8), "max_u8"))
    if suffix_bool:
        model.graph.initializer.append(numpy_helper.from_array(np.array([3], np.int64), "axis_width"))
        model.graph.initializer.append(numpy_helper.from_array(np.array([2], np.int64), "axis_height"))
        for opset in model.opset_import:
            if opset.domain in {"", "ai.onnx"}:
                opset.version = 20
    used = {name for node in model.graph.node for name in node.input}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUT_V1.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(False), OUT_V1)
    onnx.save(build(True), OUT_V2)
    print(OUT_V1)
    print(OUT_V2)
