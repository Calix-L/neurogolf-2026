#!/usr/bin/env python3
"""Task219: reuse UINT8 ReduceMax and cast only its 18-element result."""
from pathlib import Path
import onnx
from onnx import TensorProto

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tmp_v168_task148_concat_cast/task219.onnx'
OUTPUT=Path(__file__).with_name('task219_reduce_then_cast.onnx')

def build():
    m=onnx.load(SOURCE);g=m.graph
    nodes=[]
    for n in g.node:
        if n.output and n.output[0] in {'pad_9','squ_12'}:
            continue
        nodes.append(n)
        if n.output and n.output[0]=='squ_12_u8':
            nodes.append(onnx.helper.make_node('Cast',['squ_12_u8'],['squ_12'],to=TensorProto.FLOAT16))
    del g.node[:];g.node.extend(nodes)
    used={x for n in nodes for x in n.input if x}
    kept=[x for x in g.initializer if x.name in used]
    del g.initializer[:];g.initializer.extend(kept)
    del g.value_info[:]
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m,full_check=True)
    return m

if __name__=='__main__':onnx.save(build(),OUTPUT);print(OUTPUT)
