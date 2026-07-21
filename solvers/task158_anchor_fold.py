#!/usr/bin/env python3
"""Fold task158's orientation union into the row/column reductions."""

from pathlib import Path

import onnx
from onnx import helper, numpy_helper
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def build(source: Path, target: Path):
    model = onnx.load(source)
    graph = model.graph

    anchor_union = next(node for node in graph.node if "anchor_u8" in node.output)
    row_reduce = next(node for node in graph.node if "row_count_u8" in node.output)
    row_gather = next(node for node in graph.node if "anchor_row" in node.output)
    col_argmax = next(node for node in graph.node if "anchor_c_raw" in node.output)

    insert_at = list(graph.node).index(anchor_union)
    for node in (anchor_union, row_reduce, row_gather):
        graph.node.remove(node)

    axes_13 = "anchor_axes_13"
    axes_1 = "anchor_axis_1"
    graph.initializer.extend([
        numpy_helper.from_array(np.array([1, 3], np.int64), axes_13),
        numpy_helper.from_array(np.array([1], np.int64), axes_1),
    ])
    replacements = [
        helper.make_node(
            "ReduceMax", ["diag_filtered2", axes_13], ["row_count_u8"],
            keepdims=1, name="anchor_row_scores_folded"
        ),
    ]
    for offset, node in enumerate(replacements):
        graph.node.insert(insert_at + offset, node)

    col_at = list(graph.node).index(col_argmax)
    col_nodes = [
        helper.make_node(
            "Gather", ["diag_filtered2", "anchor_r"], ["anchor_orient_row"],
            axis=2, name="anchor_row_orientations"
        ),
        helper.make_node(
            "ReduceMax", ["anchor_orient_row", axes_1], ["anchor_row"],
            keepdims=1, name="anchor_col_scores_folded"
        ),
    ]
    for offset, node in enumerate(col_nodes):
        graph.node.insert(col_at + offset, node)

    del graph.value_info[:]
    graph.value_info.append(
        helper.make_tensor_value_info("_fold_patch", onnx.TensorProto.UINT8, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)


def main():
    build(
        HERE / "task158_tail_direct.onnx",
        HERE / "task158_tail_anchor_fold.onnx",
    )


if __name__ == "__main__":
    main()
