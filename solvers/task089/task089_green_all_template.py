#!/usr/bin/env python3
from pathlib import Path

import onnx


root = Path(__file__).resolve().parents[1]
m = onnx.load(root / "tmp_v119" / "task089.onnx")
g = m.graph
for n in g.node:
    if n.op_type == "QLinearConv" and n.output and n.output[0] in {"K3raw", "ctr3"}:
        assert n.input[0] == "anchor3"
        n.input[0] = "is3"
for n in list(g.node):
    if n.output and n.output[0] == "anchor3":
        g.node.remove(n)
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
dst = Path(__file__).resolve().parent / "task089_green_all_template.onnx"
onnx.save(m, dst)
print(dst)
