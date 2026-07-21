"""Analytic task110 reconstruction from independent top/left border periods."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task110_dual_border.onnx"


def init(name, value):
    return numpy_helper.from_array(np.asarray(value), name)


def main():
    here = OUT.parent
    here.mkdir(exist_ok=True)

    # For every candidate period 5..9 compare twenty valid pairs on each of
    # the top and left borders.  The two axes are kept independent, which is
    # the missing non-square branch in task017's compact graph.
    # Twelve comparisons per border are sufficient for every period through
    # nine, and match the validated task017 detector's compact window.
    pair_a = np.empty((2, 6, 12), np.int64)
    pair_b = np.empty((2, 6, 12), np.int64)
    for axis, base in enumerate((0, 29)):
        for period_id, period in enumerate(range(4, 10)):
            pair_a[axis, period_id] = base + np.arange(12)
            pair_b[axis, period_id] = base + period + np.arange(12)

    nodes = [
        helper.make_node("Slice", ["input", "starts", "top_ends", "spatial_axes"], ["top_planes"]),
        helper.make_node("Einsum", ["top_planes", "channel_ids_f"], ["top_f"], equation="bchw,c->bhw"),
        helper.make_node("Cast", ["top_f"], ["top"], to=TensorProto.UINT8),
        helper.make_node("Slice", ["input", "starts", "left_ends", "spatial_axes"], ["left_planes"]),
        helper.make_node("Einsum", ["left_planes", "channel_ids_f"], ["left_f"], equation="bchw,c->bwh"),
        helper.make_node("Cast", ["left_f"], ["left"], to=TensorProto.UINT8),
        helper.make_node("Concat", ["top", "left"], ["border_flat"], axis=2),
        helper.make_node("Gather", ["border_flat", "pair_a"], ["a"], axis=2),
        helper.make_node("Gather", ["border_flat", "pair_b"], ["b"], axis=2),
        helper.make_node("Equal", ["a", "b"], ["ab_eq"]),
        helper.make_node("Mul", ["a", "b"], ["ab_product"]),
        helper.make_node("Where", ["ab_eq", "zero_u8", "ab_product"], ["mismatches"]),
        helper.make_node("ReduceMax", ["mismatches", "last_axis"], ["period_bad"], keepdims=0),
        helper.make_node("ArgMin", ["period_bad"], ["period_ids_4d"], axis=3, keepdims=0),
        helper.make_node("Squeeze", ["period_ids_4d", "axes_01"], ["period_ids"]),
        helper.make_node("Cast", ["period_ids"], ["period_ids_i8"], to=TensorProto.INT8),
        helper.make_node("Add", ["period_ids_i8", "four_i8"], ["periods"]),
        helper.make_node("Concat", ["top", "left"], ["observed_3d"], axis=1),
        helper.make_node("Reshape", ["observed_3d", "observed_shape"], ["observed"]),
        helper.make_node("Unsqueeze", ["periods", "axis1"], ["period_columns"]),
        helper.make_node("Mod", ["positions", "period_columns"], ["phases"], fmod=1),
        helper.make_node("Cast", ["phases"], ["phases_i64"], to=TensorProto.INT64),
        helper.make_node(
            "ScatterElements", ["palette_seed", "phases_i64", "observed"], ["palettes"],
            axis=1, reduction="max"
        ),
        helper.make_node("GatherElements", ["palettes", "phases_i64"], ["filled"], axis=1),
        # The visible palette need not contain the modulus itself.  Reuse the
        # compact exact histogram classifier from task017 (the same radial
        # generator family) after selecting its row by the vertical length.
        helper.make_node("ReduceSum", ["input", "spatial_axes"], ["all_counts"], keepdims=0),
        helper.make_node("Slice", ["all_counts", "color_start", "color_end", "color_start"], ["color_counts"]),
        helper.make_node("Cast", ["color_counts"], ["color_counts_u8"], to=TensorProto.UINT8),
        helper.make_node("Gather", ["period_ids", "idx1"], ["length_id"], axis=0),
        helper.make_node("Gather", ["hist_weights", "length_id"], ["selected_hist_w"], axis=0),
        helper.make_node("Gather", ["hist_bias", "length_id"], ["selected_hist_b"], axis=0),
        helper.make_node("MatMulInteger", ["color_counts_u8", "selected_hist_w"], ["hist_logits0"]),
        helper.make_node("Add", ["hist_logits0", "selected_hist_b"], ["hist_logits"]),
        helper.make_node("ArgMax", ["hist_logits"], ["mod_id_1d"], axis=1, keepdims=0),
        helper.make_node("Squeeze", ["mod_id_1d", "axis0"], ["mod_id"]),
        helper.make_node("Gather", ["mod_values", "mod_id"], ["modulus"], axis=0),
        helper.make_node("Cast", ["filled"], ["filled_i8"], to=TensorProto.INT8),
        helper.make_node("Gather", ["filled_i8", "idx0"], ["top_border"], axis=0),
        helper.make_node("Gather", ["filled_i8", "idx1"], ["left_border"], axis=0),
        helper.make_node("Gather", ["top_border", "idx0"], ["b0"], axis=0),
        helper.make_node("Reshape", ["left_border", "row_shape"], ["brow"]),
        helper.make_node("Reshape", ["top_border", "col_shape"], ["bcol"]),
        helper.make_node("Mul", ["modulus", "two_i8"], ["twomod"]),
        helper.make_node("Sub", ["twomod", "b0"], ["corr0"]),
        helper.make_node("Sub", ["corr0", "one_i8"], ["correction"]),
        helper.make_node("Add", ["brow", "correction"], ["brow_corrected"]),
        helper.make_node("Add", ["brow_corrected", "bcol"], ["positive"]),
        helper.make_node("Mod", ["positive", "modulus"], ["pattern0"], fmod=1),
        helper.make_node("Pad", ["pattern0", "pads", "pad_value", "spatial_axes"], ["labels30"]),
        helper.make_node("Equal", ["labels30", "channel_values"], ["output"]),
    ]

    initializers = [
        init("starts", np.array([0, 0], np.int64)),
        init("top_ends", np.array([1, 29], np.int64)),
        init("left_ends", np.array([29, 1], np.int64)),
        init("spatial_axes", np.array([2, 3], np.int64)),
        init("channel_ids_f", np.arange(10, dtype=np.float32)),
        init("pair_a", pair_a), init("pair_b", pair_b),
        init("zero_u8", np.array(0, np.uint8)),
        init("last_axis", np.array([-1], np.int64)),
        init("axes_01", np.array([0, 1], np.int64)),
        init("four_i8", np.array(4, np.int8)),
        init("observed_shape", np.array([2, 29], np.int64)),
        init("axis1", np.array([1], np.int64)),
        init("positions", np.arange(29, dtype=np.int8)),
        init("palette_seed", np.zeros((2, 9), np.uint8)),
        init("idx0", np.array(0, np.int64)), init("idx1", np.array(1, np.int64)),
        init("axis0", np.array([0], np.int64)),
        init("color_start", np.array([1], np.int64)), init("color_end", np.array([10], np.int64)),
        init("row_shape", np.array([1, 1, 29, 1], np.int64)),
        init("col_shape", np.array([1, 1, 1, 29], np.int64)),
        init("one_i8", np.array(1, np.int8)), init("two_i8", np.array(2, np.int8)),
        init("pads", np.array([0, 0, 1, 1], np.int64)),
        init("pad_value", np.array(101, np.int8)),
        init("channel_values", np.array([100, 0, 1, 2, 3, 4, 5, 6, 7, 8], np.int8).reshape(1,10,1,1)),
    ]
    template = onnx.load(ROOT / "tmp_v147_task379" / "task017.onnx")
    template_init = {x.name: numpy_helper.to_array(x) for x in template.graph.initializer}
    initializers += [
        init("mod_values", template_init["mod_values"]),
        init("hist_weights", template_init["hist_weights"]),
        init("hist_bias", template_init["hist_bias"]),
    ]
    graph = helper.make_graph(
        nodes, "task110_dual_border",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1,10,30,30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1,10,30,30])],
        initializers,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
