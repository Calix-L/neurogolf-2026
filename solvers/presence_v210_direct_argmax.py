#!/usr/bin/env python3
"""Build v210 projection candidates that bypass binary occupancy tensors."""
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def build(task: int, replacements: dict[str, str], remove: set[str]) -> None:
    model = onnx.load(ROOT / "tmp_v210_pool" / f"task{task:03d}.onnx")
    nodes = list(model.graph.node)
    for node in nodes:
        for index, value in enumerate(node.input):
            if value in replacements:
                node.input[index] = replacements[value]
    nodes = [node for node in nodes if not (set(node.output) & remove)]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {value for node in nodes for value in node.input if value}
    initializers = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / f"task{task:03d}_direct_projection_argmax.onnx")


build(
    134,
    {"rocc": "rm", "cocc": "cm"},
    {"rocc_b", "rocc", "cocc_b", "cocc"},
)
build(
    185,
    {"rbin": "rproj", "cbin": "cproj"},
    {"rbin_b", "rbin", "cbin_b", "cbin"},
)
