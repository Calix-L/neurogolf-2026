#!/usr/bin/env python3
"""Shrink task138's fill plane to the 21x21 interior.

The authoritative model crops a 23x23 output-sized plane, masks its one-cell
border (and all sentinel-10 padding) to zero, fills rays, then restores the
original crop with a dynamic mask.  The crop's true fillable interior is only
21x21.  Slice that interior, map the guaranteed sentinel value 10 to zero with
Mod, fill on the smaller square, pad one zero cell around it, and merge it with
the untouched crop using Max.  The two merge operands can overlap only at an
original active-color seed, where they have the same value.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task138.onnx"
TARGET = Path(__file__).resolve().parent / "task138_inner21_mod_merge.onnx"


def add_initializer(graph, name: str, value: np.ndarray) -> None:
    graph.initializer.append(numpy_helper.from_array(value, name))


def rewrite(model: onnx.ModelProto) -> onnx.ModelProto:
    graph = model.graph
    del graph.value_info[:]

    remove_outputs = {
        "row_lt_last",
        "col_lt_last",
        "row_inner_bool",
        "col_inner_bool",
        "row_inner_bool_4",
        "col_inner_bool_4",
        "inner_mask_bool",
        "inner_color",
        "color_grid_out",
    }
    kept = [
        node for node in graph.node
        if not remove_outputs.intersection(node.output)
    ]
    del graph.node[:]
    graph.node.extend(kept)

    gt_zero = next(x for x in graph.initializer if x.name == "gt_zero")
    graph.initializer.remove(gt_zero)
    add_initializer(graph, "inner_starts", np.array([1, 1], dtype=np.int64))
    add_initializer(graph, "inner_ends", np.array([22, 22], dtype=np.int64))
    add_initializer(graph, "inner_axes", np.array([2, 3], dtype=np.int64))
    add_initializer(graph, "inner_steps", np.array([1, 1], dtype=np.int64))
    add_initializer(
        graph,
        "pad_inner_to_crop",
        np.array([0, 0, 1, 1, 0, 0, 1, 1], dtype=np.int64),
    )

    reduce_index = next(
        i for i, node in enumerate(graph.node)
        if "active_color_4" in node.output
    )
    graph.node.insert(
        reduce_index,
        helper.make_node(
            "Slice",
            ["crop_color", "inner_starts", "inner_ends", "inner_axes", "inner_steps"],
            ["inner_color_raw"],
            name="slice_true_interior",
        ),
    )
    graph.node.insert(
        reduce_index + 1,
        helper.make_node(
            "Mod",
            ["inner_color_raw", "u8_ten"],
            ["inner_color"],
            name="zero_safe_sentinel",
            fmod=0,
        ),
    )

    final_pad_index = next(
        i for i, node in enumerate(graph.node)
        if "color_grid_clamped" in node.output
    )
    graph.node.insert(
        final_pad_index,
        helper.make_node(
            "Pad",
            ["fill_back", "pad_inner_to_crop", "u8_zero"],
            ["fill_back_padded"],
            name="restore_crop_border",
            mode="constant",
        ),
    )
    graph.node.insert(
        final_pad_index + 1,
        helper.make_node(
            "Max",
            ["crop_color", "fill_back_padded"],
            ["color_grid_out"],
            name="merge_border_and_fill",
        ),
    )

    onnx.checker.check_model(model, full_check=True)
    return onnx.shape_inference.infer_shapes(model, strict_mode=True)


if __name__ == "__main__":
    TARGET.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(rewrite(onnx.load(SOURCE)), TARGET)
    print(TARGET)
