#!/usr/bin/env python3
"""Projection cross additionally constrained by the original column mask."""
from pathlib import Path
import onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(HERE/'task077_projection_cross.onnx');g=m.graph;del g.value_info[:]
base=onnx.load(ROOT/'tmp_v91/task077.onnx')
for name in ('wh','q3'):
 g.initializer.append(next(x for x in base.graph.initializer if x.name==name))
s=next(n for n in g.node if n.output and n.output[0]=='S');at=list(g.node).index(s)
g.node.insert(at,helper.make_node('MaxPool',['R'],['V'],kernel_shape=[5,1],pads=[2,0,2,0],name='vertical_seed'))
g.node.insert(at+1,helper.make_node('QLinearConv',['V','q1','zp','wh','q1','zp','q3','zp'],['V2'],pads=[0,1,0,1],name='column_constraint'))
s.input.append('V2')
onnx.checker.check_model(m,full_check=True)
p=HERE/'task077_projection_constrained.onnx';onnx.save(m,p);print(p)
