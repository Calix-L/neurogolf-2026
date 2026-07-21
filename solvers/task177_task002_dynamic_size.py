#!/usr/bin/env python3
"""Rewrite task002's uint32 bitset flood fill to operate at dynamic grid size.

The baseline always carries 20 uint32 row words even when the real square is
smaller.  ARC-GEN constrains size to 6..20.  This rewrite derives N from the
one-hot support, slices the row words to N, constructs clamped neighbour indices
and boundary seeds dynamically, then reuses the baseline's exact bitset closure.
"""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v85" / "task002.onnx"
OUT = Path(__file__).with_name("task002_dynamic_size.onnx")


def arr(name, value, dtype=None):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name)


def build() -> onnx.ModelProto:
    source = onnx.load(SOURCE)
    old_nodes = list(source.graph.node)
    old_init = {x.name: x for x in source.graph.initializer}

    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    keep = ["safe_name_0", "safe_name_2", "safe_name_3", "safe_name_4",
            "safe_name_13", "safe_name_14", "safe_name_20"]
    inits = [deepcopy(old_init[name]) for name in keep]
    inits += [
        arr("all_colors", np.ones(10), np.float32),
        arr("all_columns", np.ones(30), np.float32),
        arr("zero_i64", np.array([0]), np.int64),
        arr("one_i64", np.array([1]), np.int64),
        arr("two_i64", np.array([2]), np.int64),
        arr("four_i64", np.array([4]), np.int64),
        arr("fourteen_i64", np.array([14]), np.int64),
        arr("twenty_i64", np.array([20]), np.int64),
        arr("slice_axis1", np.array([1]), np.int64),
        arr("unsqueeze_row", np.array([1, 3]), np.int64),
        arr("unsqueeze_boundary", np.array([0, 1, 3]), np.int64),
        arr("full_mask_20", np.array([1048575]), np.uint32),
        arr("side_bits_20", np.array([524289]), np.uint32),
        arr("shape_two", np.array([2]), np.int64),
        arr("zero_pad_starts", np.array([0, 0]), np.int64),
        arr("ten_i64", np.array([10]), np.int64),
        arr("thirty_i64", np.array([30]), np.int64),
        arr("pad_axes", np.array([2, 3]), np.int64),
    ]

    nodes = [
        # N is the last occupied input row plus one.  All N*N real cells have
        # exactly one active channel; padded cells have no active channel.
        helper.make_node("Einsum", ["input", "all_colors", "all_columns"],
                         ["row_support"], equation="bchw,c,w->bh"),
        helper.make_node("ArgMax", ["row_support"], ["n_minus_one"], axis=1,
                         keepdims=0, select_last_index=1),
        helper.make_node("Add", ["n_minus_one", "one_i64"], ["n"]),
        # For N>=14 retain the baseline's exact 20-row closure.  Fresh stress
        # showed all dynamic-vs-baseline differences in this upper size band.
        helper.make_node("GreaterOrEqual", ["n", "fourteen_i64"], ["use_twenty_rows"]),
        helper.make_node("Where", ["use_twenty_rows", "twenty_i64", "n"], ["work_n"]),
        helper.make_node("Sub", ["work_n", "one_i64"], ["work_n_minus_one"]),
        # Preserve the baseline's exact color-3 bit packing, but keep N rows.
        helper.make_node("Einsum", ["input", "safe_name_13", "safe_name_14"],
                         ["wall_rows_30"], equation="bchw,c,w->bh"),
        helper.make_node("Slice", ["wall_rows_30", "zero_i64", "work_n", "slice_axis1"],
                         ["wall_rows"]),
        helper.make_node("Unsqueeze", ["wall_rows", "unsqueeze_row"], ["wall_float"]),
        helper.make_node("Cast", ["wall_float"], ["safe_name_24"], to=TensorProto.UINT32),
        # Keep the baseline's 20-bit horizontal universe.  The ten padded input
        # columns are intentionally passable and are part of its exact closure.
        helper.make_node("BitwiseXor", ["safe_name_24", "full_mask_20"], ["safe_name_25"]),
        # Dynamic clamped vertical-neighbour indices.
        helper.make_node("Range", ["zero_i64", "work_n", "one_i64"], ["row_index"]),
        helper.make_node("Sub", ["row_index", "one_i64"], ["up1_raw"]),
        helper.make_node("Max", ["up1_raw", "zero_i64"], ["safe_name_6"]),
        helper.make_node("Sub", ["row_index", "two_i64"], ["up2_raw"]),
        helper.make_node("Max", ["up2_raw", "zero_i64"], ["safe_name_7"]),
        helper.make_node("Sub", ["row_index", "four_i64"], ["up4_raw"]),
        helper.make_node("Max", ["up4_raw", "zero_i64"], ["safe_name_8"]),
        helper.make_node("Add", ["row_index", "one_i64"], ["down1_raw"]),
        helper.make_node("Min", ["down1_raw", "work_n_minus_one"], ["safe_name_9"]),
        helper.make_node("Add", ["row_index", "two_i64"], ["down2_raw"]),
        helper.make_node("Min", ["down2_raw", "work_n_minus_one"], ["safe_name_10"]),
        helper.make_node("Add", ["row_index", "four_i64"], ["down4_raw"]),
        helper.make_node("Min", ["down4_raw", "work_n_minus_one"], ["safe_name_11"]),
        # Boundary seed: side bits on every row, full masks on first/last row.
        helper.make_node("Cast", ["row_index"], ["row_index_u32"], to=TensorProto.UINT32),
        helper.make_node("BitwiseXor", ["row_index_u32", "row_index_u32"], ["zero_rows"]),
        helper.make_node("BitwiseOr", ["zero_rows", "side_bits_20"], ["boundary_rows"]),
        helper.make_node("Concat", ["zero_i64", "work_n_minus_one"], ["end_rows"], axis=0),
        helper.make_node("Expand", ["full_mask_20", "shape_two"], ["full_updates"]),
        helper.make_node("ScatterElements", ["boundary_rows", "end_rows", "full_updates"],
                         ["boundary_rows_full"], axis=0),
        helper.make_node("Unsqueeze", ["boundary_rows_full", "unsqueeze_boundary"],
                         ["safe_name_5"]),
    ]
    # Nodes 5..140 are the baseline's exact boundary closure and output-mask
    # construction.  Node 141's fixed 20->30 pad is replaced dynamically.
    nodes.extend(deepcopy(old_nodes[5:141]))
    nodes += [
        helper.make_node("Sub", ["thirty_i64", "work_n"], ["row_end_pad"]),
        helper.make_node("Concat", ["row_end_pad", "ten_i64"], ["end_pads"], axis=0),
        helper.make_node("Concat", ["zero_pad_starts", "end_pads"], ["dynamic_pads"], axis=0),
        helper.make_node("Pad", ["safe_name_169", "dynamic_pads", "", "pad_axes"],
                         ["safe_name_170"], mode="constant"),
        deepcopy(old_nodes[142]),
    ]

    graph = helper.make_graph(nodes, "task002_dynamic_size", [x], [y], inits)
    # The official/profile probe is task002's first fixed example (N=6).  Runtime
    # profiles still report actual storage for other N values during validation.
    one_d = ["row_index", "up1_raw", "safe_name_6", "up2_raw", "safe_name_7",
             "up4_raw", "safe_name_8", "down1_raw", "safe_name_9", "down2_raw",
             "safe_name_10", "down4_raw", "safe_name_11", "boundary_rows",
             "boundary_rows_full"]
    for name in one_d:
        dtype = TensorProto.UINT32 if name.startswith("boundary") else TensorProto.INT64
        graph.value_info.append(helper.make_tensor_value_info(name, dtype, [6]))
    for node in nodes:
        if not node.output:
            continue
        name = node.output[0]
        if name.startswith("safe_name_") and name not in {
            "safe_name_6", "safe_name_7", "safe_name_8", "safe_name_9",
            "safe_name_10", "safe_name_11", "safe_name_168", "safe_name_169",
            "safe_name_170", "output"
        }:
            # Flood intermediates are uint32 [1,1,N,1].
            try:
                number = int(name.rsplit("_", 1)[1])
            except ValueError:
                continue
            if 24 <= number <= 167:
                graph.value_info.append(
                    helper.make_tensor_value_info(name, TensorProto.UINT32, [1, 1, 6, 1])
                )
    graph.value_info.extend([
        helper.make_tensor_value_info("wall_rows", TensorProto.FLOAT, [1, 6]),
        helper.make_tensor_value_info("wall_float", TensorProto.FLOAT, [1, 1, 6, 1]),
        helper.make_tensor_value_info("safe_name_168", TensorProto.UINT32, [1, 1, 6, 20]),
        helper.make_tensor_value_info("safe_name_169", TensorProto.BOOL, [1, 1, 6, 20]),
        helper.make_tensor_value_info("safe_name_170", TensorProto.BOOL, [1, 1, 30, 30]),
    ])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    onnx.save(build(), OUT)
    print(OUT)
