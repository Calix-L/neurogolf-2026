#!/usr/bin/env python3
"""Flatten target masking and remove task076's 226th scatter sentinel.

Invalid updates use code 5, the neutral element for a reduction=min scatter;
valid hidden updates are codes 0/1 into background code 2.  Explicit bounds
masking preserves the old discarded -1/+225 writes.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v243_exact_rolling" / "task076.onnx"
OUTPUT = Path(__file__).with_name("task076_min_scatter.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = []
    skip = {
        "input_ch2", "not_source_component", "target_red", "target_red_flat_bool",
        "source_visible_flat_bool", "board_code_flat", "hidden_update_code",
        "hidden_updates_flat", "board_base226", "hidden_indices", "hidden_indices_flat",
        "cm_scatter226", "cm_flat225",
    }
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in skip:
            continue
        nodes.append(node)
        if out == "source_component":
            nodes.extend([
                helper.make_node("Reshape", ["source_component", "shape225"],
                                 ["source_visible_flat_bool"]),
                helper.make_node("Reshape", ["board_code", "shape225"], ["board_code_flat"]),
                helper.make_node("Where", ["source_visible_flat_bool", "zero_u8", "board_code_flat"],
                                 ["target_board_code_flat"]),
                helper.make_node("Equal", ["target_board_code_flat", "three_u8"],
                                 ["target_red_flat_bool"]),
            ])
        if out == "selected_safe_indices":
            nodes.extend([
                helper.make_node("GreaterOrEqual", ["selected_raw_indices", "zero_f16_direct"],
                                 ["selected_nonnegative"]),
                helper.make_node("Less", ["selected_raw_indices", "limit225_f16_direct"],
                                 ["selected_below_limit"]),
                helper.make_node("And", ["selected_nonnegative", "selected_below_limit"],
                                 ["selected_in_bounds"]),
                helper.make_node("And", ["selected_hidden", "selected_in_bounds"],
                                 ["valid_write"]),
                helper.make_node("Where", ["valid_write", "selected_safe_indices", "zero_i32_direct"],
                                 ["hidden_indices"]),
                helper.make_node("Reshape", ["hidden_indices", "shape15"], ["hidden_indices_flat"]),
                helper.make_node("Where", ["valid_write", "source_hidden_colors", "five_u8_remap"],
                                 ["hidden_update_code"]),
                helper.make_node("Reshape", ["hidden_update_code", "shape15"],
                                 ["hidden_updates_flat"]),
                helper.make_node("ScatterElements",
                                 ["board_code_flat", "hidden_indices_flat", "hidden_updates_flat"],
                                 ["cm_flat225"], axis=0, reduction="min"),
            ])

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array(0, np.float16), "zero_f16_direct"),
        numpy_helper.from_array(np.array(225, np.float16), "limit225_f16_direct"),
        numpy_helper.from_array(np.array(0, np.int32), "zero_i32_direct"),
    ])
    used = {name for node in nodes for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
