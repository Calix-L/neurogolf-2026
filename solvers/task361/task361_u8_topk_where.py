#!/usr/bin/env python3
"""Compact task361 with native UINT8 TopK and INT16 Where selectors."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v192_pool" / "task361.onnx"
OUTPUT = Path(__file__).resolve().parent / "task361_u8_topk_where.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    rebuilt = []
    skip_outputs = {"bg_f16", "cond", "da", "cda", "db", "cdb"}
    for node in graph.node:
        if any(out in skip_outputs for out in node.output):
            continue
        if "tk_vals" in node.output:
            rebuilt.append(helper.make_node(
                "TopK", ["bgu_flat", "k16"], ["tk_vals_u8", "tk_idx"],
                axis=1, largest=0, sorted=0, name="topk_colored_u8",
            ))
        elif "A" in node.output:
            rebuilt.append(helper.make_node(
                "Where", ["any3", "a0", "a1"], ["A"], name="select_A",
            ))
        elif "B" in node.output:
            rebuilt.append(helper.make_node(
                "Where", ["any3", "b0", "b1"], ["B"], name="select_B",
            ))
        else:
            rebuilt.append(node)
    del graph.node[:]
    graph.node.extend(rebuilt)

    used = {name for node in graph.node for name in node.input}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    live = {name for node in graph.node for name in (*node.input, *node.output) if name}
    live.update(item.name for item in (*graph.input, *graph.output, *graph.initializer))
    for item in list(graph.value_info):
        if item.name not in live:
            graph.value_info.remove(item)

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
