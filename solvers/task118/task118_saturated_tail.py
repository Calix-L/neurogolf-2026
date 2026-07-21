#!/usr/bin/env python3
"""Saturate any positive rendered cover to 255, then packed target test."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v91/task118.onnx');g=m.graph;del g.value_info[:]
pcount=next(n for n in g.node if n.output and n.output[0]=='pcount')
g.initializer.extend([
 numpy_helper.from_array(np.array(1/255,np.float32),'sat_scale'),
 numpy_helper.from_array(np.array(63,np.uint8),'target63')])
pcount.input[6]='sat_scale'
for name in ('fiv','gtp','S'):
 g.node.remove(next(n for n in g.node if name in n.output))
pad=next(n for n in g.node if n.output and n.output[0]=='Spad');at=list(g.node).index(pad)
g.node.insert(at,helper.make_node('Add',['vc','pcount'],['packed_target'],name='packed_target'))
g.node.insert(at+1,helper.make_node('Equal',['packed_target','target63'],['S'],name='target_gray'))
used={x for n in g.node for x in n.input}
for x in list(g.initializer):
 if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task118_saturated_tail.onnx';onnx.save(m,p);print(p)
