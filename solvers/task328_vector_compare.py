#!/usr/bin/env python3
"""Use row/column broadcasts for side choice and one square-inside test."""
from pathlib import Path
import onnx
from onnx import TensorProto, helper

ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v89/task328.onnx');g=m.graph
del g.value_info[:]

for name in ('dbestT','dbestB','Tle','vTie'):
    g.node.remove(next(x for x in g.node if name in x.output))
anchor=next(x for x in g.node if x.output and x.output[0]=='colorField');at=list(g.node).index(anchor)
new=[
 helper.make_node('Cast',['aH'],['aH_i8'],to=TensorProto.INT8,name='aH_i8'),
 helper.make_node('Cast',['last_u8'],['last_i8'],to=TensorProto.INT8,name='last_i8'),
 helper.make_node('Cast',['top_mrow'],['top_mrow_i8'],to=TensorProto.INT8,name='top_mrow_i8'),
 helper.make_node('Cast',['bot_mrow'],['bot_mrow_i8'],to=TensorProto.INT8,name='bot_mrow_i8'),
 helper.make_node('Add',['aH_i8','aH_i8'],['row_twice'],name='row_twice'),
 helper.make_node('Add',['last_i8','bot_mrow_i8'],['side_rhs0'],name='side_rhs0'),
 helper.make_node('Sub',['side_rhs0','top_mrow_i8'],['side_rhs'],name='side_rhs'),
 helper.make_node('LessOrEqual',['row_twice','side_rhs'],['Tle'],name='top_le_bottom'),
 helper.make_node('Equal',['row_twice','side_rhs'],['vTie'],name='vertical_tie'),
]
for i,n in enumerate(new,at):g.node.insert(i,n)

used={x for n in g.node for x in n.input}
for x in list(g.initializer):
    if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task328_vector_compare.onnx';onnx.save(m,p);print(p)
