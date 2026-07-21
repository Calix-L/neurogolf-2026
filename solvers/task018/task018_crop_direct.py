#!/usr/bin/env python3
"""Test whether the bounded source crops already isolate each creature."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task018_compact_core.onnx"
OUTPUT = HERE / "task018_compact_crop_direct.onnx"


def build():
    model = onnx.load(SOURCE)
    replacements = {
        "safe_name_119": "safe_name_115_4d",
        "safe_name_434": "safe_name_429_4d",
    }
    removed = {
        "seed1_rows", "seed1_cols", "safe_name_117", "safe_name_118", "safe_name_119",
        "seed2_rows", "seed2_cols", "safe_name_432", "safe_name_433", "safe_name_434",
    }
    nodes = []
    for node in model.graph.node:
        if any(output in removed for output in node.output):
            continue
        node.input[:] = [replacements.get(name, name) for name in node.input]
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    live = {output for node in nodes for output in node.output}
    kept = [vi for vi in model.graph.value_info if vi.name in live]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    used = {name for node in model.graph.node for name in node.input}
    kept_init = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_init)
    return model


if __name__ == "__main__":
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
