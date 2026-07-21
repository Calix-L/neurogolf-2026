#!/usr/bin/env python3
"""CP-rank-16 factorization of task264's shifted selector tensor.

T[i,h,j] = 1[j == h+i] is the coefficient tensor for multiplying a degree-2
and degree-13 polynomial.  Evaluation at 16 distinct real points followed by
interpolation gives an exact rank-16 decomposition over the reals.  Chebyshev
nodes keep the float32 Vandermonde substantially better conditioned.
"""
from __future__ import annotations

from pathlib import Path
import string

import numpy as np
import onnx
from onnx import helper, numpy_helper


SRC = Path("tmp_v212_pool/task264.onnx")
OUT = Path("solvers_agent_sparse_family_v212/task264_cp16_convolution.onnx")
SELECTORS = {"S0": 0, "S1": 1, "S2": 2}

model = onnx.load(SRC)

n = 16
points = np.cos((2 * np.arange(n) + 1) * np.pi / (2 * n))
vandermonde = np.vander(points, N=n, increasing=True)
inverse = np.linalg.inv(vandermonde)

# Small upward scale prevents float32 interpolation noise just below an exact
# positive integer from being truncated down by the downstream Cast(UINT8).
gamma = 1.001
shift = [(points ** i).astype(np.float32) for i in range(3)]
row_eval = np.stack([points ** h for h in range(14)]).astype(np.float32)
col_interp = np.zeros((n, 30), dtype=np.float32)
col_interp[:, :n] = (gamma * inverse.T).astype(np.float32)

# Confirm the stored float32 factors are a close representation before build.
reconstructed = np.einsum("ir,hr,rj->ihj", np.stack(shift), row_eval, col_interp)
target = np.zeros((3, 14, 30), dtype=np.float32)
for i in range(3):
    target[i, np.arange(14), np.arange(14) + i] = gamma
assert np.max(np.abs(reconstructed - target)) < 0.003

kept = [x for x in model.graph.initializer
        if x.name not in set(SELECTORS) | {"one1"}]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
for name, i in SELECTORS.items():
    model.graph.initializer.append(
        numpy_helper.from_array(shift[i], name=f"{name}_shift_eval"))
model.graph.initializer.extend([
    numpy_helper.from_array(row_eval, name="selector_row_eval"),
    numpy_helper.from_array(col_interp, name="selector_col_interp"),
])

# Reuse a singleton leading axis on Bc to carry output Q and remove one1[Q].
bc = next(x for x in model.graph.initializer if x.name == "Bc")
bc.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(bc).reshape(1, 10), name="Bc"))

for node in model.graph.node:
    if node.op_type != "Einsum":
        continue
    attr = next(a for a in node.attribute if a.name == "equation")
    lhs, rhs = helper.get_attribute_value(attr).decode("ascii").split("->")
    terms, inputs = lhs.split(","), list(node.input)
    assert inputs[-1] == "one1" and terms[-1] == "Q"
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
            r = next(free)
            out_inputs.extend([f"{name}_shift_eval", "selector_row_eval", "selector_col_interp"])
            out_terms.extend([r, left + r, r + right])
        else:
            out_inputs.append(name)
            out_terms.append(term)
    del node.input[:]
    node.input.extend(out_inputs)
    attr.s = (",".join(out_terms) + "->" + rhs).encode("ascii")

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
