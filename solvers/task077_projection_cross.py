#!/usr/bin/env python3
"""Detect generator rectangles from bounded row/column red projections."""
from pathlib import Path
import onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v91/task077.onnx');g=m.graph;del g.value_info[:]
for name in ('V','V2','P1','F1','P2','F2','P3','F3','S'):
 g.node.remove(next(n for n in g.node if name in n.output))
anchor=next(n for n in g.node if n.output and n.output[0]=='T');at=list(g.node).index(anchor)
nodes=[
 helper.make_node('MaxPool',['R'],['row_red'],kernel_shape=[1,13],pads=[0,6,0,6],name='row_projection'),
 helper.make_node('MaxPool',['R'],['col_red'],kernel_shape=[5,1],pads=[2,0,2,0],name='col_projection'),
 helper.make_node('Min',['row_red','col_red'],['S'],name='projection_cross'),
]
for i,n in enumerate(nodes,at):g.node.insert(i,n)
used={x for n in g.node for x in n.input}
for x in list(g.initializer):
 if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task077_projection_cross.onnx';onnx.save(m,p);print(p)
