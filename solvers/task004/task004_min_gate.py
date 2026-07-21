#!/usr/bin/env python3
"""Gate task004 moving colours numerically and remove BOOL row broadcast/Xor."""
from pathlib import Path
import onnx
from onnx import helper

HERE=Path(__file__).resolve().parent
SRC=HERE/'task004_mod_sentinel.onnx'
OUT=HERE/'task004_min_gate.onnx'
m=onnx.load(SRC);g=m.graph
rebuilt=[]
for n in g.node:
    out=n.output[0] if n.output else ''
    if out in {'row_next_b','move'}:continue
    if out=='move_vals':
        rebuilt.extend([
            # Legal objects are separated by a blank row.  A nonzero next row
            # is therefore either the same object colour or follows a zero
            # current row, so Min(vals,row_next) is the exact row-presence gate.
            helper.make_node('Min',['vals','row_next'],['move_candidate']),
            helper.make_node('Where',['endpoint','u0','move_candidate'],['move_vals']),
        ])
    else:rebuilt.append(n)
del g.node[:];g.node.extend(rebuilt);del g.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
