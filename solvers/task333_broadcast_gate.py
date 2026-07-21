#!/usr/bin/env python3
"""Gate task333's directional fills with broadcast uint8 sentinels."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v198_pool" / "task333.onnx"
OUTPUT = Path(__file__).with_name("task333_broadcast_gate.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    nodes = []
    for node in graph.node:
        output = node.output[0] if node.output else ""
        if output in {"Hmin", "Vmin"}:
            continue
        if output == "Hf":
            nodes.extend([
                helper.make_node("Where", ["rbox", "c255", "z"], ["Hgate"]),
                helper.make_node("Min", ["cmL", "cmR", "Hgate"], ["Hf"]),
            ])
            continue
        if output == "Vf":
            nodes.extend([
                helper.make_node("Where", ["cbox", "c255", "z"], ["Vgate"]),
                helper.make_node("Min", ["cmU", "cmD", "Vgate"], ["Vf"]),
            ])
            continue
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)

    changed = {"Hmin", "Vmin", "Hgate", "Vgate", "Hf", "Vf"}
    retained_info = [info for info in graph.value_info if info.name not in changed]
    del graph.value_info[:]
    graph.value_info.extend(retained_info)

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
