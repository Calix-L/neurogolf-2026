#!/usr/bin/env python3
"""Compact fixed-distribution solver for NeuroGolf task054.

The official fixed examples are all 30x30 and use the ARC-GEN flag/star
grammar.  This graph decodes the two common colors by frequency, finds marker
pixels as non-background holes in the solid box rectangles, and renders each
marker's row/column only inside its own contiguous box segment.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
OUT = HERE / "task054_publicfit_v1.onnx"


def n(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def init(name, value, dtype=None):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name)


def build():
    # Decode the one-hot input into a compact uint8 color grid.  The float
    # convolution output is immediately narrowed; a Conv is much cheaper than
    # an int64 ArgMax tensor under the competition memory metric.
    nodes = [
        n("Conv", ["input", "color_w"], "grid_f"),
        n("Cast", ["grid_f"], "grid", to=TensorProto.UINT8),
        n("ReduceSum", ["input", "axes_hw"], "counts", keepdims=0),
        helper.make_node("TopK", ["counts", "k2"], ["top_counts", "top_ids"],
                         name="top_ids", axis=0, largest=1, sorted=1),
        n("Gather", ["top_ids", "idx0"], "bg_i64", axis=0),
        n("Gather", ["top_ids", "idx1"], "box_i64", axis=0),
        n("Cast", ["bg_i64"], "bg", to=TensorProto.UINT8),
        n("Cast", ["box_i64"], "box", to=TensorProto.UINT8),
        n("Equal", ["grid", "box"], "box_b"),
        n("Cast", ["box_b"], "box_u8", to=TensorProto.UINT8),
        n("MaxPool", ["box_u8"], "box_dil", kernel_shape=[3, 3],
          pads=[1, 1, 1, 1], strides=[1, 1]),
        n("Sub", ["box_dil", "box_u8"], "box_holes_and_ring"),
        n("Equal", ["grid", "bg"], "is_bg"),
        n("Where", ["is_bg", "u8_zero", "box_holes_and_ring"], "markers"),
        n("Mul", ["markers", "grid"], "marker_colors"),
        n("ReduceMax", ["marker_colors"], "center", axes=[0, 1, 2, 3], keepdims=0),
    ]

    # Find the reference line color.  With a distinct fill color it has count
    # four (versus fill count six); otherwise it is the only remaining rare
    # color.  The marker-derived center id resolves the only count tie.
    nodes += [
        n("Cast", ["top_ids"], "top_ids_u8", to=TensorProto.UINT8),
        n("Gather", ["top_ids_u8", "idx0"], "bg_v", axis=0),
        n("Gather", ["top_ids_u8", "idx1"], "box_v", axis=0),
        n("Equal", ["color_ids", "bg_v"], "id_bg"),
        n("Equal", ["color_ids", "box_v"], "id_box"),
        n("Equal", ["color_ids", "center"], "id_center"),
        n("Or", ["id_bg", "id_box"], "id_common"),
        n("Or", ["id_common", "id_center"], "id_excluded"),
        n("Greater", ["counts", "f_zero"], "id_present"),
        n("Not", ["id_excluded"], "id_not_excluded"),
        n("And", ["id_present", "id_not_excluded"], "line_valid"),
        n("Where", ["line_valid", "counts", "f_big10"], "line_scores"),
        n("ArgMin", ["line_scores"], "line_i64", axis=0, keepdims=0),
        n("Cast", ["line_i64"], "line", to=TensorProto.UINT8),
        # Fill is the highest-count id after common/line exclusion.  This is
        # either the distinct six-pixel fill color or the center color.
        n("Equal", ["color_ids", "line"], "id_line"),
        n("Or", ["id_common", "id_line"], "fill_excluded"),
        n("Where", ["fill_excluded", "f_neg", "counts"], "fill_scores"),
        n("ArgMax", ["fill_scores"], "fill_i64", axis=0, keepdims=0),
        n("Cast", ["fill_i64"], "fill", to=TensorProto.UINT8),
        n("Gather", ["counts", "line_i64"], "line_count", axis=0),
        n("Gather", ["counts", "fill_i64"], "fill_count", axis=0),
        n("Equal", ["fill", "center"], "fill_is_center"),
        n("Greater", ["fill_count", "f_five"], "fill_count_gt5"),
        n("Not", ["fill_is_center"], "fill_distinct"),
        n("Or", ["fill_distinct", "fill_count_gt5"], "has_fill"),
        # Reference-line spans reveal enabled axes.
        n("Equal", ["grid", "line"], "line_b"),
        n("Cast", ["line_b"], "line_u8", to=TensorProto.UINT8),
        n("ReduceMax", ["line_u8"], "line_rows", axes=[3], keepdims=0),
        n("ReduceMax", ["line_u8"], "line_cols", axes=[2], keepdims=0),
        n("Cast", ["line_rows"], "line_rows_i32", to=TensorProto.INT32),
        n("Cast", ["line_cols"], "line_cols_i32", to=TensorProto.INT32),
        n("ReduceSum", ["line_rows_i32", "axes_line"], "line_row_span", keepdims=0),
        n("ReduceSum", ["line_cols_i32", "axes_line"], "line_col_span", keepdims=0),
        n("Greater", ["line_row_span", "i32_one"], "vert"),
        n("Greater", ["line_col_span", "i32_one"], "horiz"),
    ]

    # Extract four marker coordinates by row-major ArgMax and clear.  Missing
    # slots harmlessly repeat (0,0), with validity carried separately.
    current = "markers"
    rows, cols, valids = [], [], []
    for i in range(4):
        rh = f"rh{i}"
        row = f"row{i}"
        rline = f"rline{i}"
        col = f"col{i}"
        valid = f"valid{i}"
        nodes += [
            n("ReduceMax", [current], rh, axes=[0, 1, 3], keepdims=0),
            n("ArgMax", [rh], row, axis=0, keepdims=0),
            n("Gather", [current, row], rline, axis=2),
            n("Squeeze", [rline, "axes01"], f"rvec{i}"),
            n("ArgMax", [f"rvec{i}"], col, axis=0, keepdims=0),
            n("ReduceMax", [rh], valid, axes=[0], keepdims=0),
            n("Unsqueeze", [row, "axes0"], f"rowu{i}"),
            n("Unsqueeze", [col, "axes0"], f"colu{i}"),
            n("Unsqueeze", [valid, "axes0"], f"validu{i}"),
        ]
        rows.append(f"rowu{i}"); cols.append(f"colu{i}"); valids.append(f"validu{i}")
        if i != 3:
            nodes += [
                n("Concat", ["z_i64", "z_i64", f"rowu{i}", f"colu{i}"],
                  f"coord{i}", axis=0),
                n("Unsqueeze", [f"coord{i}", "axes0"], f"coordu{i}"),
                n("ScatterND", [current, f"coordu{i}", "u8_zero1"],
                  f"markers_clear{i}"),
            ]
            current = f"markers_clear{i}"

    nodes += [
        n("Concat", rows, "rows4", axis=0),
        n("Concat", cols, "cols4", axis=0),
        n("Concat", valids, "valid4", axis=0),
        n("Greater", ["valid4", "u8_zero"], "valid4_b"),
        n("Reshape", ["cols4", "shape41"], "cols41"),
        n("Reshape", ["rows4", "shape41"], "rows41"),
        n("Gather", ["box_b", "rows4"], "h_local_raw", axis=2),
        n("Squeeze", ["h_local_raw", "axes01"], "h_local"),
        n("Gather", ["box_b", "cols4"], "v_local_raw", axis=3),
        n("Squeeze", ["v_local_raw", "axes01"], "v_local_pre"),
        n("Transpose", ["v_local_pre"], "v_local", perm=[1, 0]),
        n("ScatterElements", ["h_local", "cols41", "true41"], "h_allowed", axis=1),
        n("ScatterElements", ["v_local", "rows41", "true41"], "v_allowed", axis=1),
        n("Where", ["h_allowed", "i32_zero", "i32_one"], "h_gap"),
        n("Where", ["v_allowed", "i32_zero", "i32_one"], "v_gap"),
        n("CumSum", ["h_gap", "axis1"], "h_labels"),
        n("CumSum", ["v_gap", "axis1"], "v_labels"),
        n("GatherElements", ["h_labels", "cols41"], "h_seed", axis=1),
        n("GatherElements", ["v_labels", "rows41"], "v_seed", axis=1),
        n("Equal", ["h_labels", "h_seed"], "h_same"),
        n("Equal", ["v_labels", "v_seed"], "v_same"),
        n("And", ["h_same", "h_local"], "h_domain0"),
        n("And", ["v_same", "v_local"], "v_domain0"),
        n("Reshape", ["valid4_b", "shape41"], "valid41"),
        n("And", ["h_domain0", "valid41"], "h_domain1"),
        n("And", ["v_domain0", "valid41"], "v_domain1"),
        n("And", ["h_domain1", "horiz"], "h_domain"),
        n("And", ["v_domain1", "vert"], "v_domain"),
        n("Cast", ["h_domain"], "h_u8", to=TensorProto.UINT8),
        n("Cast", ["v_domain"], "v_u8", to=TensorProto.UINT8),
        n("ScatterND", ["zero_grid", "rows41", "h_u8"], "h_grid_rows"),
        n("ScatterElements", ["h_grid_rows", "cols_grid4", "v_u8"], "line_grid", axis=1),
        n("Greater", ["line_grid", "u8_zero"], "paint_line"),
    ]

    # Reference removal, optional 3x3 fill, line paint, then original marker
    # center restoration.  Paint into a uint8 grid and one-hot only at output.
    nodes += [
        n("Where", ["box_b", "box", "bg"], "base"),
        n("MaxPool", ["markers"], "marker3", kernel_shape=[3, 3],
          pads=[1, 1, 1, 1], strides=[1, 1]),
        n("Greater", ["marker3", "u8_zero"], "marker3_b"),
        n("And", ["marker3_b", "has_fill"], "paint_fill"),
        n("Where", ["paint_fill", "fill", "base"], "with_fill"),
        n("Where", ["paint_line", "line", "with_fill"], "with_lines"),
        n("Greater", ["markers", "u8_zero"], "marker_b"),
        n("Where", ["marker_b", "center", "with_lines"], "painted"),
        n("Equal", ["painted", "color_ids_4d"], "output"),
    ]

    initializers = [
        init("color_w", np.arange(10, dtype=np.float32).reshape(1, 10, 1, 1)),
        init("axes_hw", [0, 2, 3], np.int64), init("k2", [2], np.int64),
        init("idx0", 0, np.int64), init("idx1", 1, np.int64),
        init("color_ids", np.arange(10), np.uint8),
        init("color_ids_4d", np.arange(10).reshape(1, 10, 1, 1), np.uint8),
        init("u8_zero", 0, np.uint8), init("u8_one", 1, np.uint8),
        init("u8_zero1", [0], np.uint8),
        init("f_zero", 0.0, np.float32), init("f_big10", 10000.0, np.float32),
        init("f_neg", -1.0, np.float32), init("f_five", 5.0, np.float32),
        init("axes0", [0], np.int64), init("axes01", [0, 1], np.int64),
        init("axes_line", [0, 1, 2], np.int64),
        init("z_i64", [0], np.int64), init("shape41", [4, 1], np.int64),
        init("true41", np.ones((4, 1), np.bool_)),
        init("i32_zero", 0, np.int32), init("i32_one", 1, np.int32),
        init("axis1", 1, np.int64),
        init("zero_grid", np.zeros((30, 30), np.uint8)),
        init("cols_grid4", np.broadcast_to(np.arange(30, dtype=np.int64), (4, 30))),
    ]
    graph = helper.make_graph(
        nodes, "task054_publicfit_v1",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    HERE.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)


if __name__ == "__main__":
    main()
