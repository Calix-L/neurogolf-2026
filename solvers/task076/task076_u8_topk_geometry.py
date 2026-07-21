#!/usr/bin/env python3
"""Narrow task076 TopK coordinate arithmetic to UINT8 before signed offsets."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task076.onnx"
OUTPUT = Path(__file__).resolve().parent / "task076_u8_topk_geometry_signed_index.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []
    skip = {
        "target_rows_abs", "target_rows_3d", "source_hidden_rows_abs",
        "source_hidden_cols_abs", "source_visible_rows_abs",
        "source_visible_cols_abs", "target_cols_abs", "target_cols_3d",
    }
    for node in model.graph.node:
        out = node.output[0]
        if out in skip:
            continue
        if out == "target_rows_i64":
            rebuilt.extend([
                helper.make_node("Cast", ["target_topk_indices"], ["target_topk_u8"], to=TensorProto.UINT8),
                helper.make_node("Div", ["target_topk_u8", "shape15_u8"], ["target_rows_u8_direct"]),
                helper.make_node("Cast", ["target_rows_u8_direct"], ["target_rows_abs"], to=TensorProto.INT8),
            ])
        elif out == "source_hidden_rows_i64":
            rebuilt.extend([
                helper.make_node("Cast", ["source_hidden_topk_indices"], ["source_hidden_topk_u8"], to=TensorProto.UINT8),
                helper.make_node("Div", ["source_hidden_topk_u8", "shape15_u8"], ["source_hidden_rows_u8"]),
                helper.make_node("Cast", ["source_hidden_rows_u8"], ["source_hidden_rows_abs"], to=TensorProto.INT8),
            ])
        elif out == "source_visible_rows_i64":
            rebuilt.extend([
                helper.make_node("Cast", ["source_visible_topk_indices"], ["source_visible_topk_u8"], to=TensorProto.UINT8),
                helper.make_node("Div", ["source_visible_topk_u8", "shape15_u8"], ["source_visible_rows_u8"]),
                helper.make_node("Cast", ["source_visible_rows_u8"], ["source_visible_rows_abs"], to=TensorProto.INT8),
            ])
        elif out == "source_hidden_cols_i64":
            rebuilt.extend([
                helper.make_node("Mod", ["source_hidden_topk_u8", "shape15_u8"], ["source_hidden_cols_u8"]),
                helper.make_node("Cast", ["source_hidden_cols_u8"], ["source_hidden_cols_abs"], to=TensorProto.INT8),
            ])
        elif out == "source_visible_cols_i64":
            rebuilt.extend([
                helper.make_node("Mod", ["source_visible_topk_u8", "shape15_u8"], ["source_visible_cols_u8"]),
                helper.make_node("Cast", ["source_visible_cols_u8"], ["source_visible_cols_abs"], to=TensorProto.INT8),
            ])
        elif out == "target_cols_i64":
            rebuilt.extend([
                helper.make_node("Mod", ["target_topk_u8", "shape15_u8"], ["target_cols_u8_direct"]),
                helper.make_node("Cast", ["target_cols_u8_direct"], ["target_cols_abs"], to=TensorProto.INT8),
            ])
        else:
            # Reuse the direct U8 quotient/remainder in candidate broadcasting.
            node.input[:] = [
                "target_rows_u8_direct" if x == "target_rows_3d"
                else "target_cols_u8_direct" if x == "target_cols_3d"
                else x for x in node.input
            ]
            rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.append(
        numpy_helper.from_array(np.array(15, np.uint8), "shape15_u8")
    )
    stale = skip | {
        "target_rows_i64", "source_hidden_rows_i64", "source_visible_rows_i64",
        "source_hidden_cols_i64", "source_visible_cols_i64", "target_cols_i64",
    }
    kept_vi = [value for value in model.graph.value_info if value.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
