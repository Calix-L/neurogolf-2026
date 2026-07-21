#!/usr/bin/env python3
"""Carry task366 BM/corner geometry in 4-D until its TopK flatten."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task366_keep_bm_4d.onnx"
m = onnx.load(Path(__file__).resolve().parent / "task366_keep_4d.onnx")

nodes=[]
for n in m.graph.node:
    if "f_rs114" in n.output:
        continue
    for i,x in enumerate(n.input):
        if x == "f_rs114": n.input[i] = "f_BM83"
    out = n.output[0] if n.output else ""
    if out == "f_upsl141": n.input[3] = "agent366_axis2"
    elif out == "f_up142":
        for a in n.attribute:
            if a.name == "axis": a.i = 2
    elif out == "f_lfsl146": n.input[3] = "agent366_axis3"
    elif out == "f_lf147":
        for a in n.attribute:
            if a.name == "axis": a.i = 3
    elif out == "f_colsl166":
        for a in n.attribute:
            if a.name == "axis": a.i = 3
    elif out == "f_colslT167":
        for a in n.attribute:
            if a.name == "perm": a.ints[:] = [0, 1, 3, 2]
    elif out in {"f_colsl2169", "f_rowsl2178"}:
        for a in n.attribute:
            if a.name == "axis": a.i = 3
    elif out == "f_rowsl176":
        for a in n.attribute:
            if a.name == "axis": a.i = 2
    elif out in {"f_hmin174", "f_wmin183"}:
        for a in n.attribute:
            if a.name == "axes": a.ints[:] = [0, 1, 3]
    nodes.append(n)
del m.graph.node[:];m.graph.node.extend(nodes)

# Give the zero boundary constants the same leading singleton dimensions as BM.
for item in m.graph.initializer:
    if item.name in {"f_zrow136", "f_zcol137", "f_fcol168"}:
        arr=numpy_helper.to_array(item).reshape((1,1)+tuple(numpy_helper.to_array(item).shape))
        item.CopyFrom(numpy_helper.from_array(arr,item.name))
m.graph.initializer.extend([
    numpy_helper.from_array(np.array([2],np.int64),"agent366_axis2"),
    numpy_helper.from_array(np.array([3],np.int64),"agent366_axis3"),
])
del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
