#!/usr/bin/env python3
"""Shrink task017's modulus classifier to only the genuinely ambiguous cases."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v163_generic8" / "task017.onnx"
OUTPUT = Path(__file__).with_name("task017_compact_mod_classifier.onnx")


def build() -> onnx.ModelProto:
    model = onnx.load(SOURCE)
    arrays = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}

    # The complete generated colour set identifies mod directly except when
    # max_colour==6 and length is 4 or 5.  Reuse just those two rows and the
    # m=6/7/8 columns of the already verified fixed/fresh linear classifier.
    compact_w = arrays["hist_weights"][:2, :, 2:5].copy()
    compact_b = arrays["hist_bias"][:2, 2:5].copy()

    original_nodes = list(model.graph.node)
    start = next(index for index, node in enumerate(original_nodes)
                 if "all_counts" in node.output)
    end = next(index for index, node in enumerate(original_nodes)
               if "selected_mod" in node.output)
    prefix, suffix = original_nodes[:start], original_nodes[end + 1:]

    compact = [
        helper.make_node("ReduceSum", ["input", "spatial_axes"], ["all_counts"],
                         keepdims=0),
        helper.make_node(
            "Slice", ["all_counts", "color_start", "color_end", "color_start"],
            ["color_counts"],
        ),
        helper.make_node("Cast", ["color_counts"], ["color_counts_u8"],
                         to=TensorProto.UINT8),
        helper.make_node("Min", ["length_id", "one_i64_scalar"],
                         ["amb_length_id"]),
        helper.make_node("Gather", ["compact_hist_w", "amb_length_id"],
                         ["selected_hist_w"], axis=0),
        helper.make_node("Gather", ["compact_hist_b", "amb_length_id"],
                         ["selected_hist_b"], axis=0),
        helper.make_node("MatMulInteger", ["color_counts_u8", "selected_hist_w"],
                         ["hist_logits0"]),
        helper.make_node("Add", ["hist_logits0", "selected_hist_b"],
                         ["hist_logits"]),
        helper.make_node("ArgMax", ["hist_logits"], ["amb_mod_id_1d"],
                         axis=1, keepdims=0),
        helper.make_node("Squeeze", ["amb_mod_id_1d", "axis0"], ["amb_mod_id"]),
        helper.make_node("Cast", ["amb_mod_id"], ["amb_mod_id_u8"],
                         to=TensorProto.UINT8),
        helper.make_node("Add", ["amb_mod_id_u8", "six_u8"], ["amb_mod"]),
        helper.make_node("Greater", ["color_counts", "zero_f"], ["colors_present"]),
        helper.make_node("Cast", ["colors_present"], ["colors_present_i32"],
                         to=TensorProto.INT32),
        helper.make_node("ReduceSum", ["colors_present_i32", "last_axis"],
                         ["color_count_1d"], keepdims=0),
        helper.make_node("Squeeze", ["color_count_1d", "axis0"], ["color_count"]),
        helper.make_node("Where", ["colors_present", "color_ids_u8", "zero_u8"],
                         ["present_color_ids"]),
        helper.make_node("ReduceMax", ["present_color_ids", "last_axis"],
                         ["max_color_1d"], keepdims=0),
        helper.make_node("Squeeze", ["max_color_1d", "axis0"], ["max_color"]),
        helper.make_node("Equal", ["max_color", "three_u8"], ["max_is_three"]),
        helper.make_node("Where", ["max_is_three", "four_u8", "max_color"],
                         ["default_mod"]),
        helper.make_node("Equal", ["max_color", "six_u8"], ["max_is_six"]),
        helper.make_node("Equal", ["length_id", "two_i64_scalar"],
                         ["length_is_six"]),
        helper.make_node("Equal", ["color_count", "six_i32"],
                         ["has_six_colors"]),
        helper.make_node("And", ["length_is_six", "has_six_colors"],
                         ["exact_mod_six"]),
        helper.make_node("Where", ["exact_mod_six", "six_u8", "eight_u8"],
                         ["long_max6_mod"]),
        helper.make_node("Where", ["max_is_six", "long_max6_mod", "default_mod"],
                         ["base_mod"]),
        helper.make_node("Less", ["length_id", "two_i64_scalar"],
                         ["short_length"]),
        helper.make_node("And", ["max_is_six", "short_length"], ["ambiguous"]),
        helper.make_node("Where", ["ambiguous", "amb_mod", "base_mod"],
                         ["selected_mod_u8"]),
        helper.make_node("Cast", ["selected_mod_u8"], ["selected_mod"],
                         to=TensorProto.INT8),
    ]

    del model.graph.node[:]
    model.graph.node.extend(prefix + compact + suffix)
    model.graph.initializer.extend([
        numpy_helper.from_array(compact_w, "compact_hist_w"),
        numpy_helper.from_array(compact_b, "compact_hist_b"),
        numpy_helper.from_array(np.asarray(1, np.int64), "one_i64_scalar"),
        numpy_helper.from_array(np.asarray(2, np.int64), "two_i64_scalar"),
        numpy_helper.from_array(np.asarray(3, np.uint8), "three_u8"),
        numpy_helper.from_array(np.asarray(4, np.uint8), "four_u8"),
        numpy_helper.from_array(np.asarray(6, np.uint8), "six_u8"),
        numpy_helper.from_array(np.asarray(8, np.uint8), "eight_u8"),
        numpy_helper.from_array(np.asarray(6, np.int32), "six_i32"),
        numpy_helper.from_array(np.asarray(0.0, np.float32), "zero_f"),
        numpy_helper.from_array(np.arange(1, 10, dtype=np.uint8)[None, :],
                                "color_ids_u8"),
    ])
    live = {value for node in model.graph.node for value in node.input if value}
    retained = [item for item in model.graph.initializer if item.name in live]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
