#!/usr/bin/env python3
"""Pack task096's 401 byte code LUT four entries per UINT32 parameter."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE=Path(__file__).resolve().parent
SRC=HERE/'task096_full_moment_hash.onnx'
OUT=HERE/'task096_packed_hash_lut.onnx'
m=onnx.load(SRC);g=m.graph

raw=next(numpy_helper.to_array(x) for x in g.initializer if x.name=='full_hash_lut')
packed=np.zeros((len(raw)+3)//4,np.uint32)
for i,v in enumerate(raw): packed[i//4] |= np.uint32(v) << np.uint32(8*(i%4))
g.initializer.extend([
    numpy_helper.from_array(packed,'full_hash_lut_packed'),
    numpy_helper.from_array(np.asarray(4,np.int32),'pack_four_i32'),
    numpy_helper.from_array(np.asarray(8,np.int32),'pack_eight_i32'),
])

rebuilt=[]
for n in g.node:
    if n.output==['code_pre']:
        rebuilt.extend([
            helper.make_node('Div',['hash_idx','pack_four_i32'],['hash_word_idx']),
            helper.make_node('Mod',['hash_idx','pack_four_i32'],['hash_byte_idx']),
            helper.make_node('Mul',['hash_byte_idx','pack_eight_i32'],['hash_shift_i32']),
            helper.make_node('Cast',['hash_shift_i32'],['hash_shift_u32'],to=TensorProto.UINT32),
            helper.make_node('Gather',['full_hash_lut_packed','hash_word_idx'],['hash_word_u32'],axis=0),
            helper.make_node('BitShift',['hash_word_u32','hash_shift_u32'],['hash_code_u32'],direction='RIGHT'),
            helper.make_node('Cast',['hash_code_u32'],['code_pre'],to=TensorProto.UINT8),
        ])
    else: rebuilt.append(n)
del g.node[:];g.node.extend(rebuilt)
used={x for n in g.node for x in n.input}
for init in list(g.initializer):
    if init.name not in used:g.initializer.remove(init)
del g.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
fixed={'packed_grid':(TensorProto.INT32,[11,11]),'color_grid':(TensorProto.UINT8,[11,11]),'padded_color':(TensorProto.UINT8,[30,30])}
keep=[v for v in m.graph.value_info if v.name not in fixed];del m.graph.value_info[:];m.graph.value_info.extend(keep)
m.graph.value_info.extend(helper.make_tensor_value_info(k,t,s) for k,(t,s) in fixed.items())
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
