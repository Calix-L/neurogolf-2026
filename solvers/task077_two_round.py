#!/usr/bin/env python3
"""Collapse either adjacent pair of horizontal closure rounds."""
from pathlib import Path
import sys,onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
order=sys.argv[1];assert order in ('9_then_5','5_then_9')
m=onnx.load(ROOT/'tmp_v91/task077.onnx');g=m.graph;del g.value_info[:]
for name in ('P1','F1','P2','F2','P3','F3'):
 g.node.remove(next(n for n in g.node if name in n.output))
k1,k2=(9,5) if order=='9_then_5' else (5,9)
anchor=next(n for n in g.node if n.output and n.output[0]=='S');at=list(g.node).index(anchor)
nodes=[
 helper.make_node('MaxPool',['R'],['PA'],kernel_shape=[1,k1],pads=[0,k1//2,0,k1//2],name='poolA'),
 helper.make_node('Min',['PA','V2'],['FA'],name='filterA'),
 helper.make_node('MaxPool',['FA'],['PB'],kernel_shape=[1,k2],pads=[0,k2//2,0,k2//2],name='poolB'),
 helper.make_node('Min',['PB','V2'],['F3'],name='filterB')]
for i,n in enumerate(nodes,at):g.node.insert(i,n)
onnx.checker.check_model(m,full_check=True)
p=HERE/f'task077_{order}.onnx';onnx.save(m,p);print(p)
