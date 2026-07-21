#!/usr/bin/env python3
"""Test whether task367's fifth masked propagation is redundant post-v168."""
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v168_task148_concat_cast" / "task367.onnx"
OUT = Path(__file__).resolve().parent / "task367_four_rounds.onnx"

m = onnx.load(SRC)
for n in m.graph.node:
    if n.output == ["v_fill"]:
        n.input[0] = "r4c"
needed = {x.name for x in m.graph.output}
live = []
for n in reversed(m.graph.node):
    if any(x in needed for x in n.output if x):
        live.append(n)
        needed.update(x for x in n.input if x)
live.reverse()
del m.graph.node[:]
m.graph.node.extend(live)
kept = [x for x in m.graph.initializer if x.name in needed]
del m.graph.initializer[:]
m.graph.initializer.extend(kept)
del m.graph.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
