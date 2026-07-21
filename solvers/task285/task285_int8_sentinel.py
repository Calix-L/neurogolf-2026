#!/usr/bin/env python3
"""Task285: signed sentinel removes the full-canvas Mod normalization."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tmp_v165_task191_saturated/task285.onnx'
OUTPUT=Path(__file__).with_name('task285_int8_sentinel.onnx')

def replace(m,name,value):
    x=next(x for x in m.graph.initializer if x.name==name)
    x.CopyFrom(numpy_helper.from_array(np.asarray(value),name))

def build():
    m=onnx.load(SOURCE);g=m.graph
    # absent=-1, black=0, real colors=1..9
    replace(m,'Wc',np.arange(1,11,dtype=np.float32).reshape(1,10,1,1))
    replace(m,'sentinel_bias_285',np.asarray([-1.0],np.float32))
    replace(m,'ar10',np.arange(10,dtype=np.int8).reshape(1,10,1,1))
    replace(m,'u80',np.asarray(0,np.int8))
    replace(m,'u81',np.asarray(1,np.int8))
    wl=next(x for x in g.initializer if x.name=='WLUT')
    wl.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(wl).reshape(4,1,5,9),'WLUT'))

    aliases={'g_normal':'g','mem2d':'membu'}
    nodes=[]
    for n in g.node:
        if n.output and n.output[0] in {'g_normal','mem2d'}:
            continue
        n.input[:]=[aliases.get(x,x) for x in n.input]
        if n.op_type=='Cast' and n.output and n.output[0] in {'c2d','c','equ8'}:
            next(a for a in n.attribute if a.name=='to').i=TensorProto.INT8
        if n.output and n.output[0]=='widx':
            n.input[1]='a4'
            nodes.append(onnx.helper.make_node('Unsqueeze',['a','st2'],['a4']))
        if n.output and n.output[0]=='memb':
            n.input[1]='acol4'
            nodes.append(onnx.helper.make_node('Unsqueeze',['acol','st2'],['acol4']))
        if n.output and n.output[0]=='values':
            nodes.append(onnx.helper.make_node('Cast',['cond'],['condi'],to=TensorProto.INT8))
            nodes.append(onnx.helper.make_node('Add',['vals','u81'],['vals1']))
            nodes.append(onnx.helper.make_node('Mul',['condi','vals1'],['values1']))
            nodes.append(onnx.helper.make_node('Sub',['values1','u81'],['values']))
        else:
            if n.output and n.output[0]=='newg':
                for a in n.attribute:
                    if a.name=='reduction':
                        a.s=b'max'
            nodes.append(n)
    del g.node[:];g.node.extend(nodes)
    used={x for n in nodes for x in n.input if x}
    kept=[x for x in g.initializer if x.name in used]
    del g.initializer[:];g.initializer.extend(kept)
    del g.value_info[:]
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m,full_check=True)
    return m

if __name__=='__main__':
    onnx.save(build(),OUTPUT);print(OUTPUT)
