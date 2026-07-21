#!/usr/bin/env python3
"""Remove task264 selector tensors by materializing nine static input slices."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


SRC = Path("tmp_v220_pool/task264.onnx")
OUT = Path("solvers_agent_slice_v220/task264_slice_views.onnx")
SELECTORS = {"S0": 0, "S1": 1, "S2": 2}

model = onnx.load(SRC)

# Existing Pad axes is exactly [2,3], so reuse it for all Slice nodes.
axes_name = "pad18_axes_19_12"
slice_nodes = []
slice_inits = []
for row in range(3):
    for col in range(3):
        stem = f"slice_{row}_{col}"
        starts = f"{stem}_starts"
        ends = f"{stem}_ends"
        slice_inits.extend([
            numpy_helper.from_array(np.asarray([row, col], np.int64), starts),
            numpy_helper.from_array(np.asarray([row + 14, col + 14], np.int64), ends),
        ])
        slice_nodes.append(helper.make_node(
            "Slice", ["input", starts, ends, axes_name], [stem], name=stem,
        ))

kept = [x for x in model.graph.initializer if x.name not in SELECTORS]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.initializer.extend(slice_inits)

for node in model.graph.node:
    if node.op_type != "Einsum":
        continue
    attr = next(a for a in node.attribute if a.name == "equation")
    equation = helper.get_attribute_value(attr).decode("ascii")
    lhs, rhs = equation.split("->")
    inputs = list(node.input)
    terms = lhs.split(",")
    assert len(inputs) == len(terms)
    new_inputs, new_terms = [], []
    i = 0
    while i < len(inputs):
        if inputs[i] != "input":
            new_inputs.append(inputs[i])
            new_terms.append(terms[i])
            i += 1
            continue
        # input[Z,a,j,s] * Srow[H,j] * Scol[W,s] -> slice[Z,a,H,W]
        assert i + 3 < len(inputs)
        color, sr, sc = inputs[i + 1:i + 4]
        input_term, color_term, sr_term, sc_term = terms[i:i + 4]
        assert sr in SELECTORS and sc in SELECTORS
        assert len(input_term) == 4 and len(color_term) == 1
        assert len(sr_term) == 2 and len(sc_term) == 2
        assert sr_term[1] == input_term[2] and sc_term[1] == input_term[3]
        sliced_term = input_term[:2] + sr_term[0] + sc_term[0]
        new_inputs.extend([f"slice_{SELECTORS[sr]}_{SELECTORS[sc]}", color])
        new_terms.extend([sliced_term, color_term])
        i += 4
    del node.input[:]
    node.input.extend(new_inputs)
    attr.s = (",".join(new_terms) + "->" + rhs).encode("ascii")

old_nodes = list(model.graph.node)
del model.graph.node[:]
model.graph.node.extend(slice_nodes + old_nodes)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
