#!/usr/bin/env python3
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "input_ablate"
OUT.mkdir(parents=True, exist_ok=True)
BASE = ROOT / "tmp_v98" / "task054.onnx"

base = onnx.load(BASE)
inferred = onnx.shape_inference.infer_shapes(base, strict_mode=True)
items = list(inferred.graph.input) + list(inferred.graph.output) + list(inferred.graph.value_info)
types = {x.name: x.type.tensor_type.elem_type for x in items if x.type.HasField("tensor_type")}
shapes = {x.name: tuple(d.dim_value for d in x.type.tensor_type.shape.dim)
          for x in items if x.type.HasField("tensor_type")}

for index, original in enumerate(base.graph.node):
    if len(original.output) != 1:
        continue
    old = original.output[0]
    for input_index, replacement in enumerate(original.input):
        if not replacement or types.get(replacement) != types.get(old) or shapes.get(replacement) != shapes.get(old):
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
        target = OUT / f"n{index:03d}_{original.op_type}_i{input_index}.onnx"
        try:
            onnx.checker.check_model(model, full_check=True)
            onnx.save(model, target)
        except Exception:
            continue
        print(target)
