#!/usr/bin/env python3
"""Apply an exact task379 identity that removes two 20x20 intermediates."""
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v207_pool" / "task379.onnx"
OUTPUT = Path(__file__).resolve().parent / "task379_direct_cent.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
for node in nodes:
    if node.output and node.output[0] == "cent8":
        assert node.op_type == "Where"
        assert list(node.input) == ["path", "lab_guide", "u0"]
        node.input[1] = "line2"
    if node.output and node.output[0] == "lab_gate":
        assert node.op_type == "Max"
        assert "lab_guide" in node.input
        # lab_guide = Max(lab_path, line2); Max is associative/commutative.
        inputs = []
        for value in node.input:
            inputs.extend(["lab_path", "line2"] if value == "lab_guide" else [value])
        del node.input[:]
        node.input.extend(inputs)

remove = {"lab_guide"}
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
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
