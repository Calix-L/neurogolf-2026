#!/usr/bin/env python3
"""Let scalar red statistics broadcast directly; delete four 4-byte Unsqueezes."""

from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v295_safe280" / "task131.onnx"
OUTPUT = Path(__file__).resolve().parent / "task131_drop_stat_unsqueeze.onnx"

replacement = {"redcount": "rc0", "rcol": "rcol0", "rrow": "rrow0", "rc2": "rc2_0"}
model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    if node.output and node.output[0] in replacement:
        continue
    node.input[:] = [replacement.get(name, name) for name in node.input]
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)
used = {name for node in nodes for name in node.input if name}
initializers = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
