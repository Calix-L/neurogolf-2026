#!/usr/bin/env python3
"""Specialize task092's vertical branch to the generator's <=1 vertical line."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
model = onnx.load(ROOT / "tmp_v87" / "task092.onnx")
graph = model.graph
# The source carries inferred intermediate shapes for k=5. They are advisory
# metadata, not graph semantics, and must be regenerated after narrowing TopK.
del graph.value_info[:]

# Keep the accepted horizontal branch and the first vertical TopK/Gather. Change
# only that TopK to k=1, then replace the five-lane column staging machinery.
vertical_topk = next(node for node in graph.node if "safe_name_72" in node.output)
vertical_topk.input[1] = "k1_v"
cut = next(index for index, node in enumerate(graph.node)
           if "safe_name_76" in node.output) + 1
del graph.node[cut:]

graph.initializer.extend([
    helper.make_tensor("k1_v", TensorProto.INT64, [1], [1]),
    helper.make_tensor("axes_13_v", TensorProto.INT64, [2], [1, 3]),
    helper.make_tensor("axes_12_v", TensorProto.INT64, [2], [1, 2]),
    helper.make_tensor("shape_v1", TensorProto.INT64, [4], [1, 1, 30, 1]),
])

graph.node.extend([
    helper.make_node("GatherElements", ["safe_name_46", "safe_name_73"],
                     ["v_row0"], axis=1, name="v_start_row"),
    helper.make_node("GatherElements", ["safe_name_47", "safe_name_73"],
                     ["v_row1"], axis=1, name="v_end_row"),
    helper.make_node("Unsqueeze", ["safe_name_74", "axes_13_v"],
                     ["v_valid4"], name="v_valid_unsqueeze"),
    helper.make_node("Unsqueeze", ["v_row0", "axes_13_v"],
                     ["v_row0_4"], name="v_start_unsqueeze"),
    helper.make_node("Unsqueeze", ["v_row1", "axes_13_v"],
                     ["v_row1_4"], name="v_end_unsqueeze"),
    helper.make_node("Where", ["v_valid4", "v_row0_4", "c_sent30"],
                     ["v_start"], name="v_start_or_sentinel"),
    helper.make_node("Where", ["v_valid4", "v_row1_4", "c_sent30"],
                     ["v_end"], name="v_end_or_sentinel"),
    helper.make_node("Sub", ["v_end", "v_start"], ["v_len"], name="v_length"),
    helper.make_node("Sub", ["safe_name_14", "v_start"],
                     ["v_relative_row"], name="v_relative"),
    helper.make_node("LessOrEqual", ["v_relative_row", "v_len"],
                     ["v_mask"], name="v_inside"),
    helper.make_node("Cast", ["safe_name_76"], ["v_col_i32"],
                     to=TensorProto.INT32, name="v_col_to_i32"),
    helper.make_node("Unsqueeze", ["v_col_i32", "axes_12_v"],
                     ["v_col4"], name="v_col_unsqueeze"),
    helper.make_node("Expand", ["v_col4", "shape_v1"],
                     ["v_col_grid"], name="v_col_expand"),
    helper.make_node("GatherElements", ["safe_name_69", "v_col_grid"],
                     ["v_old"], axis=3, name="v_existing"),
    helper.make_node("Unsqueeze", ["safe_name_75", "axes_13_v"],
                     ["v_color4"], name="v_color_unsqueeze"),
    helper.make_node("Where", ["v_mask", "v_color4", "v_old"],
                     ["v_updates"], name="v_merge"),
    helper.make_node("ScatterElements", ["safe_name_69", "v_col_grid", "v_updates"],
                     ["scalar_output"], axis=3, name="v_scatter"),
    helper.make_node("Equal", ["scalar_output", "safe_name_15"],
                     ["output"], name="one_hot"),
])

onnx.checker.check_model(model, full_check=True)
target = Path(__file__).resolve().parent / "task092_vertical_k1.onnx"
onnx.save(model, target)
print(target)
