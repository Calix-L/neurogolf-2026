#!/usr/bin/env python3
"""Approximate task344's nearly rank-2 final mode without intermediates."""
from pathlib import Path
import string

import numpy as np
import onnx
from onnx import helper, numpy_helper


SRC = Path("tmp_v220_pool/task344.onnx")
OUT = Path("solvers_agent_round_lowrank_v220/task344_rank2_m.onnx")

model = onnx.load(SRC)
old = next(x for x in model.graph.initializer if x.name == "M")
tensor = numpy_helper.to_array(old).astype(np.float64)
matrix = tensor.reshape(100, 3)
u, s, vt = np.linalg.svd(matrix, full_matrices=False)
left = (u[:, :2] * s[:2]).reshape(10, 10, 2).astype(np.float32)
right = vt[:2].astype(np.float32)
approx = np.einsum("pvr,rl->pvl", left, right)
print("max_abs_error", float(np.max(np.abs(approx - tensor))))
print("fro_error", float(np.linalg.norm(approx - tensor)))

kept = [x for x in model.graph.initializer if x.name != "M"]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.initializer.extend([
    numpy_helper.from_array(left, name="M_rank2_left"),
    numpy_helper.from_array(right, name="M_rank2_right"),
])

node = next(n for n in model.graph.node if n.op_type == "Einsum")
attr = next(a for a in node.attribute if a.name == "equation")
lhs, rhs = helper.get_attribute_value(attr).decode("ascii").split("->")
inputs, terms = list(node.input), lhs.split(",")
used = set("".join(terms) + rhs)
free = iter(c for c in string.ascii_letters if c not in used)
new_inputs, new_terms = [], []
for name, term in zip(inputs, terms):
    if name != "M":
        new_inputs.append(name)
        new_terms.append(term)
        continue
    assert len(term) == 3
    r = next(free)
    new_inputs.extend(["M_rank2_left", "M_rank2_right"])
    new_terms.extend([term[:2] + r, r + term[2]])
del node.input[:]
node.input.extend(new_inputs)
attr.s = (",".join(new_terms) + "->" + rhs).encode("ascii")

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
