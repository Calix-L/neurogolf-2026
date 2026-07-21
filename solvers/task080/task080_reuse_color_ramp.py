#!/usr/bin/env python3
"""Remove redundant Einsum constants in the v170 task080 model."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v170_batch_safe" / "task080.onnx"
OUTPUT = Path(__file__).resolve().parent / "task080_reuse_color_ramp.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    if node.output and node.output[0] == "safe_name_31":
        assert node.op_type == "Einsum"
        del node.input[:]
        node.input.extend(["input", "nonzero_c", "safe_name_1", "safe_name_1"])
        next(a for a in node.attribute if a.name == "equation").s = b"nchw,c,k,z->nkhz"
    elif node.output and node.output[0] == "sample_lab_f":
        assert node.op_type == "Einsum"
        del node.input[:]
        node.input.extend(["input", "safe_name_7", "safe_name_1", "sample_f", "sample_f"])
        next(a for a in node.attribute if a.name == "equation").s = b"nchw,c,k,abih,dejw->nkij"
    elif node.output and node.output[0] in {"safe_name_39", "safe_name_43", "safe_name_84"}:
        # Preserve singleton ranks through broadcasting. OneHot still receives
        # INT64, but safe_name_42 can be cast there directly.
        continue
    elif node.output and node.output[0] == "safe_name_90__narrow":
        node.op_type = "Squeeze"
        del node.input[:]
        node.input.extend(["safe_name_88"])
        del node.attribute[:]
        node.attribute.extend([onnx.helper.make_attribute("axes", [0, 1, 2])])
    for index, name in enumerate(node.input):
        if name == "safe_name_39":
            node.input[index] = "safe_name_38"
        elif name == "safe_name_43":
            node.input[index] = "safe_name_42"
        elif name == "safe_name_84":
            node.input[index] = "safe_name_83"
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)

used = {name for node in model.graph.node for name in node.input}
kept = [initializer for initializer in model.graph.initializer if initializer.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
