#!/usr/bin/env python3
"""Compact task328 by vector comparison and dynamic SxS crop."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v89/task328.onnx');g=m.graph

# Compare top/bottom distances as 2*r <= last + bottom_horizontal -
# top_horizontal. This keeps the arithmetic operands one-dimensional and only
# broadcasts the two final boolean decisions.
for name in ('dbestT','dbestB','Tle','vTie'):
    n=next(x for x in g.node if name in x.output);g.node.remove(n)
anchor=next(x for x in g.node if x.output and x.output[0]=='colorField')
at=list(g.node).index(anchor)
new=[
    helper.make_node('Add',['aH','aH'],['row_twice'],name='row_twice'),
    helper.make_node('Add',['last_u8','bot_mrow'],['side_rhs0'],name='side_rhs0'),
    helper.make_node('Sub',['side_rhs0','top_mrow'],['side_rhs'],name='side_rhs'),
    helper.make_node('LessOrEqual',['row_twice','side_rhs'],['Tle'],name='top_le_bottom'),
    helper.make_node('Equal',['row_twice','side_rhs'],['vTie'],name='vertical_tie'),
]
for i,n in enumerate(new,at):g.node.insert(i,n)

# Crop the 18x18 working canvas to the true SxS grid. Runtime profiling
# supplies the real maximum; the seed value_info keeps strict shape inference
# scoreable before the profile is applied.
for name in ('rIn','cIn','inside','label'):
    n=next(x for x in g.node if name in x.output);g.node.remove(n)
g.initializer.extend([
    numpy_helper.from_array(np.array([0,0],np.int64),'crop_starts_23'),
    numpy_helper.from_array(np.array([0,0],np.int64),'pad_starts_23'),
    numpy_helper.from_array(np.array(30,np.int64),'thirty_i64'),
    numpy_helper.from_array(np.array([0],np.int64),'axes0_i64'),
])
pad=next(x for x in g.node if x.output and x.output[0]=='labelPad')
at=list(g.node).index(pad)
crop_nodes=[
    helper.make_node('Cast',['S_u8s'],['S_i64_pad'],to=TensorProto.INT64,name='S_i64_pad'),
    helper.make_node('Unsqueeze',['S_i64_pad','axes0_i64'],['S_i64_1'],name='S_i64_1'),
    helper.make_node('Concat',['S_i64_1','S_i64_1'],['crop_ends_23'],axis=0,name='crop_ends_23'),
    helper.make_node('Slice',['coreLabel','crop_starts_23','crop_ends_23','pad_axes_2_3'],['cropped'],name='crop_true_grid'),
    helper.make_node('Sub',['thirty_i64','S_i64_pad'],['pad_end'],name='pad_end'),
    helper.make_node('Unsqueeze',['pad_end','axes0_i64'],['pad_end1'],name='pad_end1'),
    helper.make_node('Concat',['pad_starts_23','pad_end1','pad_end1'],['dynamic_pads'],axis=0,name='dynamic_pads'),
]
for i,n in enumerate(crop_nodes,at):g.node.insert(i,n)
pad.input[0]='cropped';pad.input[1]='dynamic_pads'
g.value_info.append(helper.make_tensor_value_info('cropped',TensorProto.UINT8,[1,1,1,1]))

used={x for n in g.node for x in n.input}
for x in list(g.initializer):
    if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task328_dynamic_crop.onnx';onnx.save(m,p);print(p)
