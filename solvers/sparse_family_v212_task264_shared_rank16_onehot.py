#!/usr/bin/env python3
"""Exact task264 compression: shared selector basis + OneHot + scalar reuse."""
from __future__ import annotations

from collections import Counter
from pathlib import Path
import string

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SRC = Path("tmp_v212_pool/task264.onnx")
OUT = Path("solvers_agent_sparse_family_v212/task264_shared_rank16_onehot.onnx")
SELECTORS = {"S0": 0, "S1": 1, "S2": 2}

model = onnx.load(SRC)

# The union of the three shifted 14x30 one-hot selectors has exact row rank 16.
# B is the common 16x30 row basis; Ci selects 14 consecutive basis rows.
basis = np.zeros((16, 30), dtype=np.float32)
basis[np.arange(16), np.arange(16)] = 1.0
new_inits = [numpy_helper.from_array(basis, name="selector_basis")]
for name, offset in SELECTORS.items():
    coeff = np.zeros((14, 16), dtype=np.float32)
    coeff[np.arange(14), np.arange(14) + offset] = 1.0
    new_inits.append(numpy_helper.from_array(coeff, name=f"{name}_coeff"))

# Replace the dense selector initializers, eliminate arange and the scalar one.
kept = [x for x in model.graph.initializer
        if x.name not in set(SELECTORS) | {"arange", "one1"}]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.initializer.extend(new_inits)

# Bc is already [0..9].  Give it a leading singleton and use that axis as the
# Einsum output label Q, making the separate one1[Q] initializer unnecessary.
bc = next(x for x in model.graph.initializer if x.name == "Bc")
bc_arr = numpy_helper.to_array(bc).reshape(1, 10)
bc.CopyFrom(numpy_helper.from_array(bc_arr, name="Bc"))

for node in model.graph.node:
    if node.op_type != "Einsum":
        continue
    attr = next(a for a in node.attribute if a.name == "equation")
    equation = helper.get_attribute_value(attr).decode("ascii")
    lhs, rhs = equation.split("->")
    terms = lhs.split(",")
    inputs = list(node.input)
    assert len(terms) == len(inputs) and inputs[-1] == "one1" and terms[-1] == "Q"

    # Drop one1; Q is carried by reshaped Bc instead.
    inputs.pop()
    terms.pop()
    used = set("".join(terms) + rhs)
    free = iter(c for c in string.ascii_letters if c not in used)
    out_inputs, out_terms = [], []
    for name, term in zip(inputs, terms):
        if name == "Bc":
            assert term == "a"
            out_inputs.append(name)
            out_terms.append("Qa")
        elif name in SELECTORS:
            assert len(term) == 2
            left, right = term
            rank_label = next(free)
            out_inputs.extend([f"{name}_coeff", "selector_basis"])
            out_terms.extend([left + rank_label, rank_label + right])
        else:
            out_inputs.append(name)
            out_terms.append(term)
    del node.input[:]
    node.input.extend(out_inputs)
    attr.s = (",".join(out_terms) + "->" + rhs).encode("ascii")

# Reshape the template so OneHot(axis=1) directly produces NCHW [1,10,9,9].
tpl = next(x for x in model.graph.initializer if x.name == "tpl")
tpl_arr = numpy_helper.to_array(tpl).reshape(1, 9, 9)
tpl.CopyFrom(numpy_helper.from_array(tpl_arr, name="tpl"))
model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(10, dtype=np.int64), name="onehot_depth"),
    numpy_helper.from_array(np.asarray([False, True], dtype=np.bool_), name="onehot_values"),
])

for i, node in enumerate(model.graph.node):
    if node.op_type == "Equal" and list(node.output) == ["oh"]:
        replacement = helper.make_node(
            "OneHot", ["cgrid", "onehot_depth", "onehot_values"], ["oh"],
            axis=1, name=node.name or "oh",
        )
        model.graph.node[i].CopyFrom(replacement)
        break
else:
    raise AssertionError("Equal -> oh not found")

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
