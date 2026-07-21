#!/usr/bin/env python3
"""Collapse three radius-2 horizontal closure rounds to radius 6."""
from pathlib import Path
import onnx
from onnx import helper

ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v91/task077.onnx');g=m.graph
del g.value_info[:]
for name in ('P1','F1','P2','F2','P3','F3'):
    g.node.remove(next(n for n in g.node if name in n.output))
anchor=next(n for n in g.node if n.output and n.output[0]=='S');at=list(g.node).index(anchor)
g.node.insert(at,helper.make_node('MaxPool',['R'],['Pwide'],kernel_shape=[1,13],pads=[0,6,0,6],name='wide_horizontal'))
g.node.insert(at+1,helper.make_node('Min',['Pwide','V2'],['F3'],name='wide_filter'))
onnx.checker.check_model(m,full_check=True)
p=HERE/'task077_wide_horizontal.onnx';onnx.save(m,p);print(p)
