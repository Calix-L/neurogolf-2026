#!/usr/bin/env python3
"""Exact semantic fusions for task364's lookup seeds and final color code."""

from pathlib import Path
import onnx
from onnx import helper, numpy_helper
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v98" / "task364.onnx"
OUT = Path(__file__).resolve().parent / "task364_seed_mul_removed.onnx"

m = onnx.load(SRC)
nodes = list(m.graph.node)

# tabA/tabB are zero for all codes whose center bit (16) is absent.  Therefore
# their product p2 is already zero wherever Gu is zero, making p2*Gu exact
# dead work.
for n in nodes:
    for i, x in enumerate(n.input):
        if x == "e0":
            n.input[i] = "p2"
nodes = [n for n in nodes if n.output != ["e0"]]

del m.graph.node[:]
m.graph.node.extend(nodes)
del m.graph.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
