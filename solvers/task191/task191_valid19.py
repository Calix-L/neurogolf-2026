#!/usr/bin/env python3
"""Shrink task191's six-channel validity canvas to the interior 19x19.

The following paint convolution restores the 23x23 spatial extent with a
four-cell pad.  This is an experimental boundary-equivalence candidate.
"""
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task191_valid19_paint4.onnx"

m = onnx.load(ROOT / "tmp_v98" / "task191.onnx")
del m.graph.value_info[:]
valid = next(n for n in m.graph.node if n.name == "valid_u8_q")
paint = next(n for n in m.graph.node if n.name == "paint_q")
for n, pads in ((valid, [0, 0, 0, 0]), (paint, [4, 4, 4, 4])):
    a = next(a for a in n.attribute if a.name == "pads")
    a.ints[:] = pads
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
