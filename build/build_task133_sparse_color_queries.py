#!/usr/bin/env python3
"""Replace task133's dense label canvas with sparse known-color queries."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SOURCE = Path("tmp_v282_exact_rolling/task133.onnx")
OUTPUT = Path("candidate_task133_sparse_color_queries.onnx")


def n(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def offsets(side):
    values = []
    for row in side:
        for col in side:
            values.append([row, col])
    return np.asarray(values, np.int32)


model = onnx.load(SOURCE)
old = list(model.graph.node)
nodes = []
skip = {
    "gridf", "grid", "gflat", "r30", "flatf", "flat_i", "g4",
    "grows", "gwin", "mw_b", "prow", "pwin", "pm_b",
}

for raw in old:
    output = raw.output[0] if raw.output else ""
    if output in skip:
        continue
    if output == "hit":
        nodes.extend([
            n("Not", ["mb"], "hit_not_marker"),
            n("And", ["eqhw", "cnt0"], "hit_square_nonzero"),
            n("And", ["hit_square_nonzero", "hit_not_marker"], "hit_query_mask"),
            n("Where", ["hit_query_mask", "cds", "qzp"], "hit_query_codes4d"),
            n("Reshape", ["hit_query_codes4d", "sh10"], "hit_query_codes10"),
            n("Cast", ["hit_query_codes10"], "hit_query_codes_f", to=TensorProto.FLOAT16),
            helper.make_node("TopK", ["hit_query_codes_f", "task133_topk5"],
                             ["hit_query_values", "hit_query_idx"], name="hit_query_values",
                             axis=0, largest=1, sorted=0),
            n("Sum", ["leftf", "sxlH", "h2"], "hit_cols_all_f"),
            n("Clip", ["hit_cols_all_f", "c0", "c29"], "hit_cols_all"),
            helper.make_node("Gather", ["r4", "hit_query_idx"], ["hit_rows5_f"],
                             name="hit_rows5_f", axis=1),
            helper.make_node("Gather", ["hit_cols_all", "hit_query_idx"], ["hit_cols5_f"],
                             name="hit_cols5_f", axis=1),
            n("Unsqueeze", ["hit_rows5_f", "task133_axis4"], "hit_rows5_col_f"),
            n("Unsqueeze", ["hit_cols5_f", "task133_axis4"], "hit_cols5_col_f"),
            n("Cast", ["hit_rows5_col_f"], "hit_rows5_col", to=TensorProto.INT64),
            n("Cast", ["hit_cols5_col_f"], "hit_cols5_col", to=TensorProto.INT64),
            n("Cast", ["Mcode__qsum_u8"], "hit_channel_scalar_i", to=TensorProto.INT64),
            n("Squeeze", ["hit_channel_scalar_i"], "hit_channel_scalar"),
            n("Sub", ["hit_channel_scalar", "task133_one_i64"], "hit_channel"),
            n("Expand", ["hit_channel", "task133_hit_channel_shape"], "hit_channel_col"),
            n("Concat", ["hit_channel_col", "hit_rows5_col", "hit_cols5_col"],
              "hit_query_indices", axis=4),
            helper.make_node("GatherND", ["input", "hit_query_indices"], ["hit_query_samples"],
                             name="hit_query_samples", batch_dims=1),
            n("Greater", ["hit_query_samples", "task133_zero32"], "hit_query"),
            n("Reshape", ["hit_query_idx", "task133_hit_idx_shape"], "hit_query_idx4d"),
            n("Expand", ["hit_query_idx4d", "task133_hit_scatter_shape"], "hit_scatter_idx"),
            helper.make_node("ScatterElements", ["task133_hit_false", "hit_scatter_idx", "hit_query"],
                             ["hit"], name="hit", axis=1),
        ])
        continue
    if output == "mw":
        nodes.extend([
            n("Cast", ["Ptm1"], "pattern_top_i32", to=TensorProto.INT64),
            n("Cast", ["Plm1"], "pattern_left_i32", to=TensorProto.INT64),
            n("Unsqueeze", ["hit_channel", "task133_axis0"], "pattern_mchannel_vec"),
            n("Unsqueeze", ["pattern_top_i32", "task133_axis0"], "pattern_top_vec"),
            n("Unsqueeze", ["pattern_left_i32", "task133_axis0"], "pattern_left_vec"),
            n("Concat", ["pattern_mchannel_vec", "pattern_top_vec", "pattern_left_vec"],
              "pattern_morigin", axis=0),
            n("Add", ["pattern_morigin", "task133_offsets4"], "pattern_mindices"),
            n("Unsqueeze", ["pattern_mindices", "task133_axis0"], "pattern_mindices_b"),
            helper.make_node("GatherND", ["input", "pattern_mindices_b"], ["pattern_mvalues"],
                             name="pattern_mvalues", batch_dims=1),
            n("Greater", ["pattern_mvalues", "task133_zero32"], "pattern_mbool"),
            n("Cast", ["pattern_mbool"], "pattern_mu8", to=TensorProto.UINT8),
            n("Reshape", ["pattern_mu8", "task133_shape4x4"], "mw"),
        ])
        continue
    if output == "patv":
        nodes.extend([
            n("Cast", ["Pcode__qsum_u8"], "pattern_pchannel_i32", to=TensorProto.INT64),
            n("Squeeze", ["pattern_pchannel_i32"], "pattern_pchannel_scalar"),
            n("Sub", ["pattern_pchannel_scalar", "task133_one_i64"], "pattern_pchannel"),
            n("Unsqueeze", ["pattern_pchannel", "task133_axis0"], "pattern_pchannel_vec"),
            n("Concat", ["pattern_pchannel_vec", "pattern_top_vec", "pattern_left_vec"],
              "pattern_porigin", axis=0),
            n("Add", ["pattern_porigin", "task133_offsets3"], "pattern_pindices"),
            n("Unsqueeze", ["pattern_pindices", "task133_axis0"], "pattern_pindices_b"),
            helper.make_node("GatherND", ["input", "pattern_pindices_b"], ["pattern_pvalues"],
                             name="pattern_pvalues", batch_dims=1),
            n("Greater", ["pattern_pvalues", "task133_zero32"], "pattern_pbool_flat"),
            n("Reshape", ["pattern_pbool_flat", "task133_shape3x3"], "pm_b"),
            n("And", ["pm_b", "vmask"], "patv"),
        ])
        continue
    node = deepcopy(raw)
    if output == "outgrid" and node.op_type == "Max":
        node.input[:] = [name for name in node.input if name != "grid"]
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(1, np.int64), "task133_one_i64"),
    numpy_helper.from_array(np.asarray([5], np.int64), "task133_topk5"),
    numpy_helper.from_array(np.asarray([4], np.int64), "task133_axis4"),
    numpy_helper.from_array(np.asarray([1, 5, 1, 4, 1], np.int64), "task133_hit_channel_shape"),
    numpy_helper.from_array(np.asarray([1, 5, 1, 1], np.int64), "task133_hit_idx_shape"),
    numpy_helper.from_array(np.asarray([1, 5, 1, 4], np.int64), "task133_hit_scatter_shape"),
    numpy_helper.from_array(np.zeros((1, 10, 1, 4), np.bool_), "task133_hit_false"),
    numpy_helper.from_array(np.pad(offsets([0, 1, 2, 3]), ((0, 0), (1, 0))).astype(np.int64),
                            "task133_offsets4"),
    numpy_helper.from_array(np.pad(offsets([3, 2, 1]), ((0, 0), (1, 0))).astype(np.int64),
                            "task133_offsets3"),
    numpy_helper.from_array(np.asarray([1, 1, 4, 4], np.int64), "task133_shape4x4"),
    numpy_helper.from_array(np.asarray([1, 1, 3, 3], np.int64), "task133_shape3x3"),
])

used = {name for node in nodes for name in node.input if name}
kept = [x for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
known = {value.name: value for value in model.graph.value_info}
for name in ["o0_render", "o1_render", "o2_render", "o3_render", "outgrid"]:
    replacement = helper.make_tensor_value_info(name, TensorProto.UINT8, [1, 1, 30, 30])
    if name in known:
        known[name].CopyFrom(replacement)
    else:
        model.graph.value_info.append(replacement)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
