#!/usr/bin/env python3
"""Probe ORT sparse-initializer support for task364's sparse weights/tables."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v98/task364.onnx'
OUT=Path(__file__).resolve().parent

def make(names, suffix):
 m=onnx.load(SRC); keep=[]
 for t in m.graph.initializer:
  if t.name not in names: keep.append(t); continue
  a=numpy_helper.to_array(t); nz=np.argwhere(a!=0); vals=a[tuple(nz.T)]
  sp=helper.make_sparse_tensor(numpy_helper.from_array(vals,name=t.name),numpy_helper.from_array(nz.astype(np.int64)),list(a.shape))
  m.graph.sparse_initializer.append(sp)
 del m.graph.initializer[:];m.graph.initializer.extend(keep)
 p=OUT/f'task364_sparse_{suffix}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)

for n in ('Wcol2','Wc','tabA','tabB'):
 try:make({n},n)
 except Exception as e:print(n,type(e).__name__,e)
try:make({'Wcol2','Wc','tabA','tabB'},'all')
except Exception as e:print('all',type(e).__name__,e)
