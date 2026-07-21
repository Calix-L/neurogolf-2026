#!/usr/bin/env python3
"""Task234: use UINT8 rather than FLOAT16 for boolean ArgMax masks."""
from pathlib import Path
import onnx
from onnx import TensorProto

ROOT=Path(__file__).resolve().parents[1]
SOURCE=ROOT/'tmp_v168_task148_concat_cast/task234.onnx'
OUTPUT=Path(__file__).with_name('task234_u8_argmax.onnx')

def build():
    m=onnx.load(SOURCE)
    for n in m.graph.node:
        if n.op_type=='Cast' and n.output and n.output[0] in {'cast_26','cast_29'}:
            next(a for a in n.attribute if a.name=='to').i=TensorProto.UINT8
    del m.graph.value_info[:]
    m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
    onnx.checker.check_model(m,full_check=True)
    return m

if __name__=='__main__':
    OUTPUT.parent.mkdir(parents=True,exist_ok=True)
    onnx.save(build(),OUTPUT);print(OUTPUT)
