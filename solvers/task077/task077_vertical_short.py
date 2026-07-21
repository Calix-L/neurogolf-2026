#!/usr/bin/env python3
"""Transpose closure to exploit generator rectangle height <= 3."""
from pathlib import Path
import onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v91/task077.onnx');g=m.graph;del g.value_info[:]
# Remove all morphology after red mask and before final red-preservation T.
for name in ('V','V2','P1','F1','P2','F2','P3','F3','S'):
 g.node.remove(next(n for n in g.node if name in n.output))
anchor=next(n for n in g.node if n.output and n.output[0]=='T');at=list(g.node).index(anchor)
nodes=[
 helper.make_node('MaxPool',['R'],['H'],kernel_shape=[1,5],pads=[0,2,0,2],name='horizontal_seed'),
 helper.make_node('QLinearConv',['H','q1','zp','wv','q1','zp','q3','zp'],['H2'],pads=[1,0,1,0],name='vertical_constraint'),
 helper.make_node('MaxPool',['R'],['PV'],kernel_shape=[5,1],pads=[2,0,2,0],name='vertical_fill'),
 helper.make_node('Min',['PV','H2'],['FV'],name='vertical_filter'),
 helper.make_node('QLinearConv',['FV','q1','zp','wh','q1','zp','q3','zp'],['S'],pads=[0,1,0,1],name='horizontal_finish'),
]
for i,n in enumerate(nodes,at):g.node.insert(i,n)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task077_vertical_short.onnx';onnx.save(m,p);print(p)
