#!/usr/bin/env python3
"""Drop the redundant all-ones width operand from task080's count Einsum."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v170_batch_safe" / "task080.onnx"
OUTPUT = Path(__file__).resolve().parent / "task080_drop_ones30.onnx"

model = onnx.load(SOURCE)
for node in model.graph.node:
    if node.output and node.output[0] == "safe_name_31":
        assert node.op_type == "Einsum"
        assert list(node.input) == [
            "input", "nonzero_c", "ones30", "safe_name_1", "safe_name_1"
        ]
        del node.input[:]
        node.input.extend(["input", "nonzero_c", "safe_name_1", "safe_name_1"])
        for attribute in node.attribute:
            if attribute.name == "equation":
                attribute.s = b"nchw,c,k,z->nkhz"

used = {name for node in model.graph.node for name in node.input}
kept = [initializer for initializer in model.graph.initializer if initializer.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
