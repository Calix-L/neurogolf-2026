#!/usr/bin/env python3
"""Probe removing exclusion rings from selected magnification match kernels."""
from pathlib import Path
import sys,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
branches=[int(x) for x in sys.argv[1]]
m=onnx.load(HERE/'task158_diagonal_packed.onnx');g=m.graph
for i in branches:
 name=f'w_pair{i}';x=next(x for x in g.initializer if x.name==name);a=numpy_helper.to_array(x)[:,:,1:-1,1:-1].copy()
 at=list(g.initializer).index(x);del g.initializer[at];g.initializer.insert(at,numpy_helper.from_array(a,name))
 n=next(n for n in g.node if n.output and n.output[0]==f'pair_u8{i}')
 for attr in n.attribute:
  if attr.name=='kernel_shape':attr.ints[:]=list(a.shape[-2:])
  if attr.name=='pads':attr.ints[:]=[0,0,0,0]
onnx.checker.check_model(m,full_check=True)
p=HERE/f"task158_crop_pair_{''.join(map(str,branches))}.onnx";onnx.save(m,p);print(p)
