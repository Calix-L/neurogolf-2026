#!/usr/bin/env python3
"""Ablate one binary-lifting propagation step from the current v98 graph."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
stages = {
    30: "h2a", 33: "h4a", 36: "h8a",
    39: "vd1", 42: "vd2", 45: "vd4", 48: "vd8",
    51: "vu2", 54: "vu4", 57: "vu8",
    64: "h1b", 67: "h2b", 70: "h4b",
}
for node_index, tag in stages.items():
    model = onnx.load(ROOT / "tmp_v98" / "task187.onnx")
    removed_output = model.graph.node[node_index].output[0]
    replacement = model.graph.node[node_index].input[0]
    drop = {node_index - 2, node_index - 1, node_index}
    nodes = []
    for index, node in enumerate(model.graph.node):
        if index in drop:
            continue
        for input_index, name in enumerate(node.input):
            if name == removed_output:
                node.input[input_index] = replacement
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    used = {name for node in model.graph.node for name in node.input}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    target = OUT / f"task187_v98_no_{tag}.onnx"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)
