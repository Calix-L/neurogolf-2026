#!/usr/bin/env python3
"""Replace individual task187 nodes by one compatible input.

This is a semantic ablation search, not an optimizer pass.  It exposes
generator-domain redundancies that ordinary graph optimizers cannot prove.
"""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "input_ablate"
OUT.mkdir(exist_ok=True)
BASE = ROOT / "tmp_v98" / "task187.onnx"


def tensor_types(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    items = list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info)
    return {item.name: item.type.tensor_type.elem_type for item in items if item.type.HasField("tensor_type")}


base = onnx.load(BASE)
types = tensor_types(base)
for index, original in enumerate(base.graph.node):
    if len(original.output) != 1:
        continue
    old = original.output[0]
    for input_index, replacement in enumerate(original.input):
        if not replacement or types.get(replacement) != types.get(old):
            continue
        model = onnx.load(BASE)
        nodes = []
        for current_index, node in enumerate(model.graph.node):
            if current_index == index:
                continue
            for slot, name in enumerate(node.input):
                if name == old:
                    node.input[slot] = replacement
            nodes.append(node)
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        del model.graph.value_info[:]
        used = {name for node in model.graph.node for name in node.input}
        kept = [item for item in model.graph.initializer if item.name in used]
        del model.graph.initializer[:]
        model.graph.initializer.extend(kept)
        target = OUT / f"n{index:02d}_{original.op_type}_i{input_index}.onnx"
        try:
            onnx.checker.check_model(model, full_check=True)
            onnx.save(model, target)
        except Exception:
            continue
        print(target)
