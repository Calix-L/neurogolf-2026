#!/usr/bin/env python3
"""Exact task148 compaction via shared zero columns and narrow state folds."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v166_concat_cast" / "task148.onnx"
OUTPUT = Path(__file__).resolve().parent / "task148_dynamic_right_compact.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []
    skip = {
        "row_tail", "col_valid", "right_red_area", "right_red_area_b",
        "right_rows_f", "right_rows",
        "tail_dest_sel", "inner_tail",
        "right_rows_top", "source_right_rows",
        "source_right_flag_i", "shift_rl", "shift_lr_sel", "shift_rl_sel", "signed_shift",
    }
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in skip:
            # Replacements are inserted at stable downstream points.
            if out == "right_rows_f":
                rebuilt.extend([
                    helper.make_node(
                        "ArgMax", ["col_valid_f"], ["right_col_global"],
                        axis=3, keepdims=0, select_last_index=1,
                    ),
                    helper.make_node(
                        "Reshape", ["right_col_global", "shape1_i64_direct"], ["right_col_index"]
                    ),
                    helper.make_node(
                        "Add", ["right_col_index", "one_i64_direct"], ["right_col_end"]
                    ),
                    helper.make_node(
                        "Concat", ["starts_right_prefix", "right_col_index"],
                        ["starts_right_dynamic"], axis=0,
                    ),
                    helper.make_node(
                        "Concat", ["ends_right_prefix", "right_col_end"],
                        ["ends_right_dynamic"], axis=0,
                    ),
                    helper.make_node(
                        "Slice",
                        ["input", "starts_right_dynamic", "ends_right_dynamic", "axes_chw"],
                        ["right_rows_f"],
                    ),
                    helper.make_node("Cast", ["right_rows_f"], ["right_rows"], to=TensorProto.BOOL),
                    helper.make_node(
                        "Sub", ["right_col_index", "seven_i64_direct"], ["right_col_local"]
                    ),
                    helper.make_node(
                        "Cast", ["right_col_local"], ["right_col_local_u8"], to=TensorProto.UINT8
                    ),
                    helper.make_node(
                        "Equal", ["right_area_coords", "right_col_local_u8"],
                        ["right_area_col_mask"],
                    ),
                    helper.make_node(
                        "And", ["right_rows", "right_area_col_mask"], ["right_red_area_b"]
                    ),
                ])
            elif out == "signed_shift":
                rebuilt.extend([
                    helper.make_node(
                        "Mul", ["source_left_flag_i", "two_i8_direct"], ["source_sign_twice"]
                    ),
                    helper.make_node("Sub", ["source_sign_twice", "one_i"], ["source_sign"]),
                    helper.make_node(
                        "Mul", ["shift_lr", "source_sign"], ["signed_shift"]
                    ),
                ])
            elif out == "inner_tail":
                rebuilt.extend([
                    helper.make_node("Cast", ["row_tail_f"], ["row_tail_u8"], to=TensorProto.UINT8),
                    helper.make_node(
                        "Where", ["dest_tail", "eight_u8", "row_tail_u8"], ["inner_tail"]
                    ),
                ])
            elif out == "source_right_rows":
                rebuilt.append(
                    helper.make_node("Xor", ["row_has_8", "source_left_rows"], ["source_right_rows"])
                )
            continue

        if out == "red23_b":
            # Repeating the already-live 24x1 false Scatter base is exactly
            # equivalent to the separate dense 24x6 false initializer.
            node.input[:] = ["left_rows"] + ["zero_rows_b"] * 6 + ["right_red_area_b"]
        elif out == "label_base_top":
            # col_valid_f contains exact 0/1 values; skip BOOL round-trip.
            node.input[0] = "col_valid_f"
            for attr in node.attribute:
                if attr.name == "to":
                    attr.i = TensorProto.UINT8
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([7], np.int64), "seven_i64_direct"),
        numpy_helper.from_array(np.asarray([1], np.int64), "shape1_i64_direct"),
        numpy_helper.from_array(np.asarray([1], np.int64), "one_i64_direct"),
        numpy_helper.from_array(np.asarray([2, 0], np.int64), "starts_right_prefix"),
        numpy_helper.from_array(np.asarray([3, 24], np.int64), "ends_right_prefix"),
        numpy_helper.from_array(
            np.arange(5, dtype=np.uint8).reshape(1, 1, 1, 5), "right_area_coords"
        ),
        numpy_helper.from_array(np.asarray(2, np.int8), "two_i8_direct"),
    ])
    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    # Dynamic Slice has a statically known extent here, but ONNX's generic
    # shape inferencer cannot recover it from runtime starts/ends.
    model.graph.value_info.append(
        helper.make_tensor_value_info("right_rows_f", TensorProto.FLOAT, [1, 1, 24, 1])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
