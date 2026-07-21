#!/usr/bin/env python3
"""Recover task148's one-per-row cyan markers from column moments."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v188_pool" / "task148.onnx"
OUTPUT = Path(__file__).resolve().parent / "task148_marker_moment.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt: list[onnx.NodeProto] = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out == "c8_top":
            rebuilt.extend([
                helper.make_node(
                    "Einsum",
                    ["input", "c8_selector_f32", "column_moment_f32"],
                    ["marker_col_full_f"],
                    equation="bchw,qc,w->bqh",
                ),
                helper.make_node(
                    "Slice",
                    ["marker_col_full_f", "starts_top", "ends_top", "axes_row"],
                    ["marker_col_top_f"],
                ),
                helper.make_node(
                    "Unsqueeze", ["marker_col_top_f", "axis3_i64"],
                    ["marker_col_top_4d_f"],
                ),
                helper.make_node(
                    "Cast", ["marker_col_top_4d_f"], ["marker_col"],
                    to=TensorProto.INT64,
                ),
            ])
            continue
        if out == "marker_col":
            # Replaced together with the wide c8_top slice.
            continue
        if out == "c8_top_b":
            rebuilt.extend([
                helper.make_node(
                    "Cast", ["marker_col"], ["marker_col_u8"],
                    to=TensorProto.UINT8,
                ),
                helper.make_node(
                    "Where", ["row_has_8", "marker_col_u8", "c99_u8"],
                    ["marker_col_valid_u8"],
                ),
                helper.make_node(
                    "Equal", ["col_coords", "marker_col_valid_u8"], ["c8_top_b"]
                ),
            ])
            continue
        if out == "marker_col_u8":
            # Already produced beside the reconstructed cyan mask.
            continue
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    channel = np.zeros((1, 10), dtype=np.float32)
    channel[0, 8] = 1.0
    model.graph.initializer.extend([
        numpy_helper.from_array(channel, "c8_selector_f32"),
        numpy_helper.from_array(np.arange(30, dtype=np.float32), "column_moment_f32"),
        numpy_helper.from_array(np.asarray([3], dtype=np.int64), "axis3_i64"),
    ])

    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model.graph.value_info.extend([
        helper.make_tensor_value_info(
            "right_rows_f", TensorProto.FLOAT, [1, 1, 24, 1]
        )
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
