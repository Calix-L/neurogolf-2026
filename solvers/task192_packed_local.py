#!/usr/bin/env python3
"""Fuse domain coding and 2x2 colored-core detection in one sparse Conv."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v89/task192.onnx');g=m.graph

# score = 10*is_inside(current) + number of non-background cells in the
# current 2x2 window. Kernel extent 11 keeps the maximum useful board 20x20.
shape=(1,10,11,11); coords=[]; vals=[]
for ch in range(10):
    coords.append(np.ravel_multi_index((0,ch,0,0),shape));vals.append(10 if ch==0 else 11)
for ch in range(1,10):
    for r,c in ((0,1),(1,0),(1,1)):
        coords.append(np.ravel_multi_index((0,ch,r,c),shape));vals.append(1)
order=np.argsort(coords)
sp=helper.make_sparse_tensor(
    numpy_helper.from_array(np.asarray(vals,np.float32)[order],'packed_w_values'),
    numpy_helper.from_array(np.asarray(coords,np.int64)[order],'packed_w_indices'),shape)
g.sparse_initializer.append(sp)
for x in list(g.initializer):
    if x.name in {'w','b'}:g.initializer.remove(x)
g.initializer.extend([
    numpy_helper.from_array(np.array(14,np.float32),'fourteen_f'),
    numpy_helper.from_array(np.array(10,np.float32),'ten_f'),
])
conv=g.node[0];conv.input[:]=['input','packed_w_values'];conv.output[0]='packed_score'
del conv.attribute[:]
conv.attribute.extend([helper.make_attribute('kernel_shape',[11,11])])
for n in list(g.node[1:4]):g.node.remove(n)
g.node.insert(1,helper.make_node('Equal',['packed_score','fourteen_f'],['erodeb'],name='colored_core'))
cover=next(n for n in g.node if n.output and n.output[0]=='coverd')
del cover.attribute[:];cover.attribute.extend([
    helper.make_attribute('kernel_shape',[2,2]),helper.make_attribute('pads',[1,1,0,0]),helper.make_attribute('strides',[1,1])])
outb=next(n for n in g.node if n.output and n.output[0]=='outb');g.node.remove(outb)
idx=next(n for n in g.node if n.output and n.output[0]=='idx2');at=list(g.node).index(idx)
g.node.insert(at,helper.make_node('Less',['packed_score','ten_f'],['outb'],name='outside_mask'))
used={x for n in g.node for x in n.input}
for x in list(g.initializer):
    if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task192_packed_local.onnx';onnx.save(m,p);print(p)
