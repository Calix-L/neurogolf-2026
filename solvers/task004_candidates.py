#!/usr/bin/env python3
"""Build task004 candidates that remove the complementary `stay` tensor."""
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v207_pool" / "task004.onnx"
OUT = Path(__file__).resolve().parent


def save_without_stay(name: str, replacement: str) -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    for node in nodes:
        if node.output and node.output[0] == "scalar_out":
            node.input[0] = replacement
    nodes = [node for node in nodes if not (node.output and node.output[0] == "stay")]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {value for node in nodes for value in node.input if value}
    initializers = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / name)


save_without_stay("task004_max_vals_shifted.onnx", "vals")
