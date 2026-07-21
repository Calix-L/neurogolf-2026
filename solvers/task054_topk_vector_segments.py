#!/usr/bin/env python3
"""Exact batched segments plus one-shot marker NonZero for task054."""

from pathlib import Path

import numpy as np
import onnx
import onnxoptimizer
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task054_fast" / "task054_shape_compact.onnx"
TARGET = Path(__file__).resolve().parent / "task054_topk_vector_segments.onnx"


def node(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    nodes = old[:108]
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([1, 1, 4, 1], np.int64), name="tv_shape4"),
        numpy_helper.from_array(np.ones((1, 1, 4, 1), np.bool_), name="tv_true4"),
        numpy_helper.from_array(np.asarray([4], np.int64), name="tv_k4"),
    ])

    # Marker order is immaterial: every marker receives the same decoded star
    # and direction colors.  NonZero yields 2--4 row-major coordinates.  Append
    # marker one four times and slice the first four positions, making missing
    # slots harmless duplicates without a 30x30 clear-and-rescan tensor.
    nodes.extend([
        node("NonZero", ["safe_name_92"], "tv_marker_nz"),
        node("Gather", ["tv_marker_nz", "safe_name_13"], "tv_rows_raw_1", axis=0),
        node("Gather", ["tv_marker_nz", "safe_name_32"], "tv_cols_raw_1", axis=0),
        node("Squeeze", ["tv_rows_raw_1", "safe_name_33"], "tv_rows_raw"),
        node("Squeeze", ["tv_cols_raw_1", "safe_name_33"], "tv_cols_raw"),
        node("Gather", ["tv_rows_raw", "safe_name_33"], "tv_first_row", axis=0),
        node("Gather", ["tv_cols_raw", "safe_name_33"], "tv_first_col", axis=0),
        node("Concat", ["tv_rows_raw", "tv_first_row", "tv_first_row",
                        "tv_first_row", "tv_first_row"], "tv_rows_padded", axis=0),
        node("Concat", ["tv_cols_raw", "tv_first_col", "tv_first_col",
                        "tv_first_col", "tv_first_col"], "tv_cols_padded", axis=0),
        helper.make_node("Slice", ["tv_rows_padded", "safe_name_33", "tv_k4", "safe_name_33"],
                         ["safe_name_308"]),
        helper.make_node("Slice", ["tv_cols_padded", "safe_name_33", "tv_k4", "safe_name_33"],
                         ["tv_cols4"]),
        node("Reshape", ["safe_name_308", "tv_shape4"], "tv_rows4d"),
        node("Reshape", ["tv_cols4", "tv_shape4"], "tv_cols4d"),
        node("Gather", ["safe_name_58", "safe_name_308"], "tv_h_local", axis=2),
        node("Gather", ["safe_name_58", "tv_cols4"], "tv_v_local_raw", axis=3),
        node("Transpose", ["tv_v_local_raw"], "tv_v_local", perm=[0, 1, 3, 2]),
        node("ScatterElements", ["tv_h_local", "tv_cols4d", "tv_true4"],
             "tv_h_allowed", axis=3),
        node("ScatterElements", ["tv_v_local", "tv_rows4d", "tv_true4"],
             "tv_v_allowed", axis=3),
        node("Where", ["tv_h_allowed", "safe_name_44", "safe_name_45"], "tv_h_gap"),
        node("Where", ["tv_v_allowed", "safe_name_44", "safe_name_45"], "tv_v_gap"),
        node("CumSum", ["tv_h_gap", "safe_name_32"], "tv_h_labels"),
        node("CumSum", ["tv_v_gap", "safe_name_32"], "tv_v_labels"),
        node("GatherElements", ["tv_h_labels", "tv_cols4d"], "tv_h_seed_labels", axis=3),
        node("GatherElements", ["tv_v_labels", "tv_rows4d"], "tv_v_seed_labels", axis=3),
        node("Equal", ["tv_h_labels", "tv_h_seed_labels"], "tv_h_same"),
        node("Equal", ["tv_v_labels", "tv_v_seed_labels"], "tv_v_same"),
        node("And", ["tv_h_same", "tv_h_local"], "tv_h_domain"),
        node("And", ["tv_v_same", "tv_v_local"], "tv_v_domain"),
        node("Reshape", ["safe_name_166", "safe_name_16"], "tv_hflag"),
        node("Reshape", ["safe_name_163", "safe_name_16"], "tv_vflag"),
        node("And", ["tv_h_domain", "tv_hflag"], "tv_h_lines"),
        node("And", ["tv_v_domain", "tv_vflag"], "tv_v_lines"),
        node("Cast", ["tv_h_lines"], "tv_h_lines_u8", to=TensorProto.UINT8),
        node("Cast", ["tv_v_lines"], "tv_v_lines_u8", to=TensorProto.UINT8),
        node("Flatten", ["tv_h_lines_u8"], "safe_name_307", axis=3),
        node("Transpose", ["tv_v_lines_u8"], "safe_name_313", perm=[0, 1, 3, 2]),
    ])

    # Original sparse line union, with the shared four-column vector cast once.
    nodes.extend(old[index] for index in range(230, 233))
    nodes.append(node("Cast", ["tv_cols4"], "safe_name_316", to=TensorProto.INT32))
    nodes.extend(old[index] for index in range(240, 244))

    # Original 3x3 stencil, now directly consuming the TopK row/column vectors.
    for index in range(246, 256):
        item = onnx.NodeProto()
        item.CopyFrom(old[index])
        if index == 246:
            item.input[0] = "safe_name_308"
        elif index == 247:
            item.input[0] = "tv_cols4"
        nodes.append(item)
    # All four coordinates are valid (missing slots duplicate marker one), so
    # the reference fill flag alone selects fill color versus preserved box.
    fill = onnx.NodeProto()
    fill.CopyFrom(old[259])
    fill.input[0] = "safe_name_332"
    nodes.append(fill)
    nodes.extend(old[index] for index in range(260, 263))

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    used = {name for item in nodes for name in item.input}
    initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    passes = [
        "eliminate_nop_cast", "eliminate_nop_flatten",
        "eliminate_consecutive_idempotent_ops", "eliminate_nop_concat",
        "eliminate_nop_transpose", "fuse_consecutive_concats",
        "fuse_consecutive_squeezes", "fuse_consecutive_transposes",
        "eliminate_common_subexpression", "eliminate_deadend",
        "eliminate_identity", "eliminate_unused_initializer",
        "eliminate_duplicate_initializer",
    ]
    model = onnxoptimizer.optimize(model, passes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
