#!/usr/bin/env python3
"""Normalize task133's moving 4x6 pattern window to a compact 3x3 kernel."""
from pathlib import Path
import sys
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from solvers.opt_common import topological_sort
SRC=ROOT/'tmp_v98/task133.onnx'
OUT=Path(__file__).resolve().parent/'task133_normalized_pattern.onnx'
m=onnx.load(SRC)

# Query the 3x3 source bounding box directly, in the same reversed order used
# by the old moving window.  The old support begins at row wy-1, column wx.
for t in m.graph.initializer:
 if t.name in {'i_row','i_col'}:
  t.CopyFrom(numpy_helper.from_array(np.array([3,2,1],np.float16),t.name))
 elif t.name=='sizes2':t.CopyFrom(numpy_helper.from_array(np.array([1,1,6,6],np.int64),t.name))
 elif t.name=='sizes3':t.CopyFrom(numpy_helper.from_array(np.array([1,1,9,9],np.int64),t.name))
 elif t.name=='sizes4':t.CopyFrom(numpy_helper.from_array(np.array([1,1,12,12],np.int64),t.name))

for n in m.graph.node:
 if n.output==['prr']:n.input[:]=['Ptm1','i_row']
 elif n.output==['pcr']:n.input[:]=['Plm1','i_col']

# Moving the kernel support to its origin must be offset by moving every seed
# in the opposite direction. H is the branch magnification for each color.
insert=next(i for i,n in enumerate(m.graph.node) if n.output==['mrc'])
extra=[
 helper.make_node('Sub',['wy','one'],['dym1']),
 helper.make_node('Mul',['H','dym1'],['drow']),
 helper.make_node('Sub',['mr0','drow'],['mr_norm']),
 helper.make_node('Clip',['mr_norm','c0','c29'],['mr_clip']),
 helper.make_node('Sub',['wx','one'],['dxm1']),
 helper.make_node('Mul',['H','dxm1'],['dcol']),
 helper.make_node('Sub',['mc0','dcol'],['mc_norm0']),
]
nodes=list(m.graph.node);nodes[insert:insert]=extra
for n in nodes:
 if n.output==['mc']:n.input[0]='mc_norm0'
 elif n.output==['mrc']:n.input[:]=['mr_clip','mc']
 elif n.output and n.output[0].startswith('stamp'):
  mag=int(n.output[0][-1]);next(a for a in n.attribute if a.name=='pads').ints[:]=[3*mag-1,3*mag-1,0,0]
del m.graph.node[:];m.graph.node.extend(nodes)
del m.graph.value_info[:]
m=topological_sort(m)
m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
