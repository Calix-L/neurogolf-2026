#!/usr/bin/env python3
"""Exact structural probes for the v167 task204 graph."""

from pathlib import Path
import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v167_batch_exact" / "task204.onnx"


def prune(model: onnx.ModelProto) -> None:
    graph = model.graph
    used = {name for node in graph.node for name in node.input if name}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    del graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)


def shared_square_axis() -> Path:
    """Reuse the row extent for columns because generated grids are square."""
    model = onnx.load(SOURCE)
    graph = model.graph
    removed = {"colp30", "colp30_u8", "colc_u8"}
    old = [node for node in graph.node if any(name in removed for name in node.output)]
    insert_at = min(list(graph.node).index(node) for node in old)
    for node in old:
        graph.node.remove(node)
    graph.node.insert(
        insert_at,
        helper.make_node(
            "Transpose", ["rowr_u8"], ["colc_u8"],
            perm=[0, 1, 3, 2], name="square_extent_transpose",
        ),
    )
    prune(model)
    target = HERE / "task204_shared_square_axis.onnx"
    onnx.save(model, target)
    print(target)
    return target


if __name__ == "__main__":
    shared_square_axis()
