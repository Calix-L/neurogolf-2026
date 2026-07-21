#!/usr/bin/env python3
"""Safe task076 memory cuts: flattened target mask + sentinel-free renderer.

Two exact rewrites are combined:

1. Build the target-red mask after flattening ``board_code`` and the source
   component.  This removes one redundant 15x15 BOOL tensor.
2. For padded/inactive hidden updates, scatter each source cell's original
   value back to its own source index.  This removes the 226-element sentinel
   pad and the post-scatter slice while preserving every inactive write.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task076.onnx"
OUTPUT = Path(__file__).resolve().parent / "task076_sentinel_free_flat_target.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []

    for node in model.graph.node:
        out = node.output[0] if node.output else ""

        # Rebuilt in flattened form immediately after source_component.
        if out in {
            "input_ch2",
            "not_source_component",
            "target_red",
            "target_red_flat_bool",
            "source_visible_flat_bool",
            "board_code_flat",
        }:
            continue

        if out == "source_component":
            rebuilt.append(node)
            rebuilt.extend([
                helper.make_node(
                    "Reshape", ["source_component", "shape225"], ["source_visible_flat_bool"]
                ),
                helper.make_node("Reshape", ["board_code", "shape225"], ["board_code_flat"]),
                helper.make_node(
                    "Where",
                    ["source_visible_flat_bool", "zero_u8", "board_code_flat"],
                    ["target_board_code_flat"],
                ),
                helper.make_node(
                    "Equal", ["target_board_code_flat", "three_u8"], ["target_red_flat_bool"]
                ),
            ])
            continue

        # Inactive updates now restore the chosen source TopK cell rather than
        # writing color 0 to a throw-away sentinel.
        if out == "hidden_update_code":
            # Rebuilt below after valid_write also excludes the old sentinel
            # indices -1 and +225.
            continue

        if out == "hidden_updates_flat":
            continue

        if out == "board_base226":
            continue

        if out == "selected_safe_indices":
            rebuilt.extend([
                helper.make_node(
                    "Gather",
                    ["source_hidden_topk_u8", "slice225_starts"],
                    ["safe_source_index_u8"],
                    axis=0,
                ),
                helper.make_node(
                    "Cast",
                    ["safe_source_index_u8"],
                    ["safe_source_indices_f16"],
                    to=TensorProto.FLOAT16,
                ),
                helper.make_node(
                    "Less", ["selected_raw_indices", "direct_zero_f16"], ["selected_index_negative"]
                ),
                helper.make_node(
                    "Add", ["selected_raw_indices", "direct_one_f16"], ["selected_index_plus_one"]
                ),
                # ScatterElements on 226 elements maps a negative index i to
                # 226+i.  On 225 elements, i+1 maps to the same physical cell.
                helper.make_node(
                    "Where",
                    ["selected_index_negative", "selected_index_plus_one", "selected_raw_indices"],
                    ["selected_index_adjusted"],
                ),
                helper.make_node(
                    "Equal", ["selected_raw_indices", "direct_neg_one_f16"], ["selected_is_neg_sentinel"]
                ),
                helper.make_node(
                    "Equal", ["selected_raw_indices", "direct_225_f16"], ["selected_is_pos_sentinel"]
                ),
                helper.make_node(
                    "Or",
                    ["selected_is_neg_sentinel", "selected_is_pos_sentinel"],
                    ["selected_is_sentinel"],
                ),
                helper.make_node(
                    "Not", ["selected_is_sentinel"], ["selected_not_sentinel"]
                ),
                helper.make_node(
                    "And",
                    ["selected_not_sentinel", "selected_hidden"],
                    ["valid_write"],
                ),
                helper.make_node(
                    "Where",
                    ["valid_write", "selected_index_adjusted", "safe_source_indices_f16"],
                    ["hidden_indices_safe_f16"],
                ),
                helper.make_node(
                    "Cast", ["hidden_indices_safe_f16"], ["hidden_indices"], to=TensorProto.INT32
                ),
                helper.make_node("Reshape", ["hidden_indices", "shape15"], ["hidden_indices_flat"]),
                helper.make_node(
                    "Gather",
                    ["source_hidden_colors_raw", "slice225_starts"],
                    ["safe_source_color"],
                    axis=0,
                ),
                helper.make_node(
                    "Where",
                    ["valid_write", "source_hidden_colors", "safe_source_color"],
                    ["hidden_update_code"],
                ),
                helper.make_node("Reshape", ["hidden_update_code", "shape15"], ["hidden_updates_flat"]),
            ])
            continue

        if out in {"hidden_indices", "hidden_indices_flat"}:
            continue

        if out == "cm_scatter226":
            rebuilt.append(
                helper.make_node(
                    "ScatterElements",
                    ["board_code_flat", "hidden_indices_flat", "hidden_updates_flat"],
                    ["cm_flat225"],
                    axis=0,
                )
            )
            continue

        if out == "cm_flat225":
            # The replacement ScatterElements already has this output name.
            continue

        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    model.graph.initializer.extend([
        numpy_helper.from_array(np.array(0, np.float16), "direct_zero_f16"),
        numpy_helper.from_array(np.array(1, np.float16), "direct_one_f16"),
        numpy_helper.from_array(np.array(-1, np.float16), "direct_neg_one_f16"),
        numpy_helper.from_array(np.array(225, np.float16), "direct_225_f16"),
    ])

    # Remove renderer-only constants (sentinel and 226-pad) from parameter cost.
    used = {name for node in model.graph.node for name in node.input if name}
    live_initializers = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(live_initializers)

    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
