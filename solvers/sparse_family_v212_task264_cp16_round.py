#!/usr/bin/env python3
"""Stabilize CP16 task264 integer-valued Einsum scalars with Round before Cast."""
from pathlib import Path

import onnx
from onnx import helper


SRC = Path("solvers_agent_sparse_family_v212/task264_cp16_convolution.onnx")
OUT = Path("solvers_agent_sparse_family_v212/task264_cp16_round.onnx")

model = onnx.load(SRC)
nodes = []
rounded = 0
for node in model.graph.node:
    if node.op_type == "Cast" and len(node.input) == 1 and node.input[0].startswith("e"):
        old = node.input[0]
        new = old + "_rounded"
        nodes.append(helper.make_node("Round", [old], [new], name=new))
        node.input[0] = new
        rounded += 1
    nodes.append(node)
assert rounded == 8
del model.graph.node[:]
model.graph.node.extend(nodes)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
