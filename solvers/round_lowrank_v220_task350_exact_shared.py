#!/usr/bin/env python3
"""Exactly factor task350 R0/R2's duplicated leading slices inside one Einsum."""
from pathlib import Path
import string

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v220_pool/task350.onnx"
OUTPUT = Path(__file__).resolve().parent / "task350_exact_shared.onnx"

model = onnx.load(SOURCE)
arrays = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
targets = ("R0", "R2")
factors = {}
for name in targets:
    array = arrays[name]
    unique = []
    assignment = []
    for item in array:
        found = next((i for i, value in enumerate(unique) if np.array_equal(item, value)), None)
        if found is None:
            found = len(unique)
            unique.append(item)
        assignment.append(found)
    assert len(unique) == 2
    left = np.eye(2, dtype=np.float32)[assignment]
    right = np.stack(unique).astype(np.float32)
    assert np.array_equal(np.einsum("ar,rbc->abc", left, right), array)
    factors[name] = (left, right)

kept = [x for x in model.graph.initializer if x.name not in targets]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
for name, (factor_left, factor_right) in factors.items():
    model.graph.initializer.extend([
        numpy_helper.from_array(factor_left, name=f"{name}_left"),
        numpy_helper.from_array(factor_right, name=f"{name}_right"),
    ])

node = next(n for n in model.graph.node if n.op_type == "Einsum")
attr = next(a for a in node.attribute if a.name == "equation")
lhs, rhs = helper.get_attribute_value(attr).decode().split("->")
terms = lhs.split(",")
used = set("".join(terms) + rhs)
free = iter(c for c in string.ascii_letters if c not in used)
new_inputs, new_terms = [], []
for name, term in zip(node.input, terms):
    if name not in factors:
        new_inputs.append(name)
        new_terms.append(term)
        continue
    assert len(term) == 3
    rank_label = next(free)
    new_inputs.extend([f"{name}_left", f"{name}_right"])
    new_terms.extend([term[0] + rank_label, rank_label + term[1:]])
del node.input[:]
node.input.extend(new_inputs)
attr.s = (",".join(new_terms) + "->" + rhs).encode()

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
