#!/usr/bin/env python3
"""Detect task251 rectangle interiors via four directional red witnesses."""
from pathlib import Path
import onnx
import numpy as np
from onnx import numpy_helper

root=Path(__file__).resolve().parents[1]
m=onnx.load(root/'tmp_v89'/'task251.onnx')
prefix=[]
for node in m.graph.node:
    prefix.append(node)
    if node.output and node.output[0]=='blacki': break

def pool(name,pads):
    # A five-cell one-sided window includes self, which is harmless because
    # blue candidates are black.  It witnesses a red border <=4 cells away.
    return onnx.helper.make_node('MaxPool',['redi'],[name],kernel_shape=[1,5] if name in {'left','right'} else [5,1],pads=pads,strides=[1,1])

nodes=prefix+[
    pool('left',[0,4,0,0]), pool('right',[0,0,0,4]),
    pool('up',[4,0,0,0]), pool('down',[0,0,4,0]),
    onnx.helper.make_node('MaxPool',['redi'],['he'],kernel_shape=[1,5],dilations=[1,2],pads=[0,4,0,4],strides=[1,1]),
    onnx.helper.make_node('Pad',['redi','hpads'],['hpad'],mode='constant'),
    onnx.helper.make_node('MaxPool',['hpad'],['h3'],kernel_shape=[1,3],dilations=[1,3],strides=[1,1]),
    onnx.helper.make_node('Max',['he','h3'],['hf']),
    onnx.helper.make_node('MaxPool',['redi'],['ve'],kernel_shape=[5,1],dilations=[2,1],pads=[4,0,4,0],strides=[1,1]),
    onnx.helper.make_node('Pad',['redi','vpads'],['vpad'],mode='constant'),
    onnx.helper.make_node('MaxPool',['vpad'],['v3'],kernel_shape=[3,1],dilations=[3,1],strides=[1,1]),
    onnx.helper.make_node('Max',['ve','v3'],['vf']),
    onnx.helper.make_node('Min',['blacki','left','right','up','down','hf','vf'],['blue']),
    onnx.helper.make_node('Sub',['blacki','blue'],['ch0']),
    onnx.helper.make_node('Concat',['ch0','blue','redi'],['oh3'],axis=1),
    onnx.helper.make_node('Pad',['oh3','pads'],['output'],mode='constant'),
]
del m.graph.node[:];m.graph.node.extend(nodes)
used={x for n in nodes for x in n.input}
kept=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(kept)
m.graph.initializer.extend([
    numpy_helper.from_array(np.array([0,0,0,3,0,0,0,3],np.int64),name='hpads'),
    numpy_helper.from_array(np.array([0,0,3,0,0,0,3,0],np.int64),name='vpads'),
])
m.graph.name='task251_directional'
onnx.checker.check_model(m,full_check=True)
out=Path(__file__).resolve().parent/'task251_directional.onnx';onnx.save(m,out);print(out)
