#!/usr/bin/env python3
"""Collapse task324's pure-major row/column selector branches."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v97" / "task324.onnx"
OUTPUT = Path(__file__).resolve().parent / "task324_direct_pair_select.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    removed_outputs = {
        "m0row_no", "m0col_no", "m1row_no", "m1col_no",
        "pure1row", "pure1col", "pure0row", "pure0col",
        "pure1row_u8", "pure1col_u8", "pure0row_u8", "pure0col_u8",
        "p1rowc", "p1colc", "p0rowc", "p0colc",
    }
    kept = [node for node in graph.node if not any(out in removed_outputs for out in node.output)]
    insert_at = next(i for i, node in enumerate(kept) if "p1rowc" in node.input)
    selectors = [
        helper.make_node("Where", ["m0row", "zero_u8", "rowmax"], ["p1rowc"], name="direct_p1row"),
        helper.make_node("Where", ["m0col", "zero_u8", "colmax"], ["p1colc"], name="direct_p1col"),
        helper.make_node("Where", ["m1row", "zero_u8", "rowmax"], ["p0rowc"], name="direct_p0row"),
        helper.make_node("Where", ["m1col", "zero_u8", "colmax"], ["p0colc"], name="direct_p0col"),
    ]
    del graph.node[:]
    graph.node.extend(kept[:insert_at] + selectors + kept[insert_at:])
    live = {name for node in graph.node for name in (*node.input, *node.output) if name}
    live.update(item.name for item in (*graph.input, *graph.output, *graph.initializer))
    stale = [item for item in graph.value_info if item.name not in live]
    for item in stale:
        graph.value_info.remove(item)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
