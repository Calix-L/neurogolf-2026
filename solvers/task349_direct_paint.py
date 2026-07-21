#!/usr/bin/env python3
"""Render task349 halo=3 and center=9 directly from exact-width row states."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v98/task349.onnx'
OUT=Path(__file__).resolve().parent/'task349_direct_paint.onnx'
m=onnx.load(SRC)

# Convolving a length-2r vertical center run with impulses at offsets -r,+r
# yields its length-4r halo. A center impulse adds 6 on top of halo color 3.
w=np.zeros((1,5,11,20),np.int8)
pt,pl=5,14
for level in range(5):
 r=level+1
 halo_kx=range(pl-(3*r-1),pl+r+1)
 center_kx=range(pl-(2*r-1),pl+1)
 for x in halo_kx:
  w[0,level,pt-r,x]=3
  w[0,level,pt+r,x]=3
 for x in center_kx:w[0,level,pt,x]=6
old=next(t for t in m.graph.initializer if t.name=='halo_weight_i8')
old.CopyFrom(numpy_helper.from_array(w,'halo_weight_i8'))

drop={'halo3','mul9'}; nodes=[]
for n in m.graph.node:
 if any(o in drop for o in n.output):continue
 n.input[:]=['halo_u8' if x=='halo3' else x for x in n.input]
 if n.output==['color_valid']:
  n.input[:]=[x for x in n.input if x!='mul9']
 nodes.append(n)
del m.graph.node[:];m.graph.node.extend(nodes)
used={x for n in nodes for x in n.input};keep=[t for t in m.graph.initializer if t.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(keep)
del m.graph.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
