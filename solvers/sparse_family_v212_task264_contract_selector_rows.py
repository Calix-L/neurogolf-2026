#!/usr/bin/env python3
"""Contract task264 selector axes that are summed nowhere else in each Einsum."""
from __future__ import annotations

from pathlib import Path
from collections import Counter

import numpy as np
import onnx
from onnx import helper, numpy_helper


SRC = Path("tmp_v212_pool/task264.onnx")
OUT = Path("solvers_agent_sparse_family_v212/task264_contract_selector_rows.onnx")
SELECTORS = {"S0", "S1", "S2"}

model = onnx.load(SRC)

# Each selector is one-hot by row.  Its first equation label is a dangling
# reduction label, so Einsum sees only sum(axis=0).
for init in model.graph.initializer:
    if init.name not in SELECTORS:
        continue
    a = numpy_helper.to_array(init)
    assert a.shape == (14, 30)
    reduced = a.sum(axis=0, dtype=np.float32)
    init.CopyFrom(numpy_helper.from_array(reduced, name=init.name))

for node in model.graph.node:
    if node.op_type != "Einsum":
        continue
    attr = next(a for a in node.attribute if a.name == "equation")
    equation = helper.get_attribute_value(attr).decode("ascii")
    lhs, rhs = equation.split("->")
    terms = lhs.split(",")
    assert len(terms) == len(node.input)
    counts = Counter("".join(terms))
    changed = False
    for i, name in enumerate(node.input):
        if name not in SELECTORS:
            continue
        term = terms[i]
        assert len(term) == 2
        dangling, spatial = term
        assert counts[dangling] == 1 and dangling not in rhs
        terms[i] = spatial
        changed = True
    assert changed
    attr.s = (",".join(terms) + "->" + rhs).encode("ascii")

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
