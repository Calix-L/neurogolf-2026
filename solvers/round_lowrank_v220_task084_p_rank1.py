#!/usr/bin/env python3
"""Approximate task084's nearly rank-one P directly inside its final Einsum."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v220_pool/task084.onnx"
OUTPUT = Path(__file__).resolve().parent / "task084_p_rank1.onnx"

model = onnx.load(SOURCE)
item = next(x for x in model.graph.initializer if x.name == "P")
array = numpy_helper.to_array(item).astype(np.float64)
u, s, vt = np.linalg.svd(array, full_matrices=False)
left = (u[:, 0] * s[0]).astype(np.float32)
right = vt[0].astype(np.float32)
approx = np.outer(left, right)
print("max_abs", float(np.max(np.abs(approx - array))), "fro", float(np.linalg.norm(approx - array)))

kept = [x for x in model.graph.initializer if x.name != item.name]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.initializer.extend([
    numpy_helper.from_array(left, name="P_left"),
    numpy_helper.from_array(right, name="P_right"),
])

node = next(n for n in model.graph.node if n.op_type == "Einsum")
attr = next(a for a in node.attribute if a.name == "equation")
lhs, rhs = helper.get_attribute_value(attr).decode().split("->")
new_inputs, new_terms = [], []
for name, term in zip(node.input, lhs.split(",")):
    if name == "P":
        assert len(term) == 2
        new_inputs.extend(["P_left", "P_right"])
        new_terms.extend([term[0], term[1]])
    else:
        new_inputs.append(name)
        new_terms.append(term)
del node.input[:]
node.input.extend(new_inputs)
attr.s = (",".join(new_terms) + "->" + rhs).encode()

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
