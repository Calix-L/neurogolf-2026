#!/usr/bin/env python3
"""Enumerate task076's sparse masks with NonZero instead of padded FP16 TopK."""

from pathlib import Path

import onnx
import numpy as np
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v307_safe009" / "task076.onnx"
OUTPUT = Path(__file__).with_name("task076_nonzero_sparse.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = []
    skip = {
        # Replaced sparse enumerators and their padded-TopK validity maps.
        "target_red_flat", "target_topk_values", "selected_active",
        "selected_active_2d", "source_hidden_flat", "source_hidden_topk_values",
        "source_hidden_active", "selected_hidden", "source_visible_flat",
        "source_visible_topk_values", "source_visible_active",
        # Every NonZero entry is active, so these padded-entry branches vanish.
        "cand_inactive", "cand_cell_ok",
        # NonZero hidden entries are active; keep the gathered colors directly.
        "source_hidden_colors_raw", "source_hidden_colors",
        # valid_write is exactly the bounds predicate for real hidden entries.
        "valid_write",
    }

    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in skip:
            # Replace each TopK at its original graph position so dependencies
            # and the established deterministic coordinate order stay simple.
            if out == "target_topk_values":
                nodes.extend([
                    helper.make_node("NonZero", ["target_red_flat_bool"],
                                     ["target_nonzero_2d"]),
                    helper.make_node("Squeeze", ["target_nonzero_2d", "slice225_starts"],
                                     ["target_topk_indices"]),
                ])
            elif out == "source_hidden_topk_values":
                nodes.extend([
                    helper.make_node("NonZero", ["source_hidden_flat_bool"],
                                     ["hidden_nonzero_2d"]),
                    helper.make_node("Squeeze", ["hidden_nonzero_2d", "slice225_starts"],
                                     ["source_hidden_topk_indices"]),
                ])
            elif out == "source_visible_topk_values":
                nodes.extend([
                    helper.make_node("NonZero", ["source_visible_flat_bool"],
                                     ["visible_nonzero_2d"]),
                    helper.make_node("Squeeze", ["visible_nonzero_2d", "slice225_starts"],
                                     ["source_visible_topk_indices"]),
                ])
            elif out == "source_hidden_colors_raw":
                replacement = onnx.NodeProto()
                replacement.CopyFrom(node)
                replacement.output[0] = "source_hidden_colors"
                nodes.append(replacement)
            continue

        replacement = onnx.NodeProto()
        replacement.CopyFrom(node)
        # The candidate list has no padded visible entries.
        if out == "cand_cell_ok_u8":
            replacement.input[0] = "cand_good"
        # Real hidden entries only need the established bounds guard.
        if out in {"hidden_indices", "hidden_update_code"}:
            replacement.input[0] = "selected_in_bounds"
        if out in {"hidden_indices_flat", "hidden_updates_flat"}:
            replacement.input[1] = "shape_flat_dynamic"
        nodes.append(replacement)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([-1], np.int64), "shape_flat_dynamic")
    )
    used = {name for node in nodes for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
