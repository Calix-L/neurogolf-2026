#!/usr/bin/env python3
"""Factor one 2-D initializer to its best rank-one approximation in an Einsum."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


parser = argparse.ArgumentParser()
parser.add_argument("task", type=int)
parser.add_argument("name")
parser.add_argument("output", type=Path)
args = parser.parse_args()
root = Path(__file__).resolve().parents[1]
model = onnx.load(root / f"tmp_v220_pool/task{args.task:03d}.onnx")
item = next(x for x in model.graph.initializer if x.name == args.name)
array = numpy_helper.to_array(item).astype(np.float64)
assert array.ndim == 2
u, s, vt = np.linalg.svd(array, full_matrices=False)
left = (u[:, 0] * s[0]).astype(np.float32)
right = vt[0].astype(np.float32)
print("max_abs", float(np.max(np.abs(np.outer(left, right) - array))),
      "rel_fro", float(np.linalg.norm(s[1:]) / np.linalg.norm(s)))

kept = [x for x in model.graph.initializer if x.name != item.name]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.initializer.extend([
    numpy_helper.from_array(left, name=f"{args.name}_left"),
    numpy_helper.from_array(right, name=f"{args.name}_right"),
])
for node in model.graph.node:
    if node.op_type != "Einsum" or args.name not in node.input:
        continue
    attr = next(a for a in node.attribute if a.name == "equation")
    lhs, rhs = helper.get_attribute_value(attr).decode().split("->")
    new_inputs, new_terms = [], []
    for name, term in zip(node.input, lhs.split(",")):
        if name == args.name:
            assert len(term) == 2
            new_inputs.extend([f"{args.name}_left", f"{args.name}_right"])
            new_terms.extend([term[0], term[1]])
        else:
            new_inputs.append(name)
            new_terms.append(term)
    del node.input[:]
    node.input.extend(new_inputs)
    attr.s = (",".join(new_terms) + "->" + rhs).encode()

model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
args.output.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, args.output)
print(args.output)
