#!/usr/bin/env python3
"""Crop task133's provably-zero 4x6 reconstruction window to its 3x3 support.

The ARC generator's source creature lives in a 3x3 box.  In the existing
coordinate convention `pat[0:3,1:4]` is that box; row 3 and columns 0,4,5 are
only boundary sentinels.  Query the 3x3 support directly and compensate each
correlation pad for the removed leading/trailing zeros.
"""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v98/task133.onnx'
OUT=Path(__file__).resolve().parent/'task133_crop_pattern.onnx'
m=onnx.load(SRC)

repl={
 'i_row':np.array([2,1,0],np.float16),
 'i_col':np.array([2,1,0],np.float16),
 'sizes2':np.array([1,1,6,6],np.int64),
 'sizes3':np.array([1,1,9,9],np.int64),
 'sizes4':np.array([1,1,12,12],np.int64),
}
for t in m.graph.initializer:
 if t.name in repl:t.CopyFrom(numpy_helper.from_array(repl[t.name],t.name))

pads={
 'stamp1':[2,2,0,0],
 'stamp2':[5,5,0,0],
 'stamp3':[8,8,0,0],
 'stamp4':[11,11,0,0],
}
for n in m.graph.node:
 if n.output and n.output[0] in pads:
  next(a for a in n.attribute if a.name=='pads').ints[:]=pads[n.output[0]]

del m.graph.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
onnx.checker.check_model(m,full_check=True)
onnx.save(m,OUT);print(OUT)
