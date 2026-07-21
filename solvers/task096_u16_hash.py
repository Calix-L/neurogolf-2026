#!/usr/bin/env python3
"""Use a smaller perfect hash and UINT16 modular arithmetic for task096."""
from pathlib import Path
import importlib.util

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE=Path(__file__).resolve().parent
SRC=HERE/'task096_full_moment_hash.onnx'
OUT=HERE/'task096_u16_hash.onnx'
MOD,A,B,C=356,181,124,64

# Reuse the exhaustive legal-key enumerator without duplicating its proof code.
spec=importlib.util.spec_from_file_location('full_builder',HERE/'build_full_moment_hash.py')
full=importlib.util.module_from_spec(spec);spec.loader.exec_module(full)

m=onnx.load(SRC);g=m.graph
lut=np.zeros(MOD,np.uint8)
for (n,v),code in full.legal_keys().items():
    h=(A*n+B*v+C*n*v)%MOD
    assert lut[h] in (0,code),(h,lut[h],code)
    lut[h]=code
packed=np.zeros((MOD+3)//4,np.uint32)
for i,v in enumerate(lut):packed[i//4]|=np.uint32(v)<<np.uint32(8*(i%4))
g.initializer.extend([
    numpy_helper.from_array(np.asarray(MOD,np.uint16),'u16_mod'),
    numpy_helper.from_array(np.asarray(A,np.uint16),'u16_a'),
    numpy_helper.from_array(np.asarray(B,np.uint16),'u16_b'),
    numpy_helper.from_array(np.asarray(C,np.uint16),'u16_c'),
    numpy_helper.from_array(packed,'u16_hash_packed'),
    numpy_helper.from_array(np.asarray(4,np.int32),'pack_four_i32'),
    numpy_helper.from_array(np.asarray(8,np.int32),'pack_eight_i32'),
])

drop={'max_var_i32','count_var_i32','hash_n','hash_v','hash_nv','hash_partial',
      'hash_raw','hash_idx','code_pre'}
rebuilt=[]
for n in g.node:
    out=n.output[0] if n.output else ''
    if out=='selected_count_i32':
        rebuilt.extend([
            helper.make_node('Cast',['top_colors_0'],['count_u16'],to=TensorProto.UINT16),
            helper.make_node('Cast',['max_var_f32'],['var_u16'],to=TensorProto.UINT16),
            helper.make_node('Mod',['var_u16','u16_mod'],['var_mod_u16']),
            helper.make_node('Mul',['count_u16','var_mod_u16'],['nv_raw_u16']),
            helper.make_node('Mod',['nv_raw_u16','u16_mod'],['nv_mod_u16']),
            helper.make_node('Mul',['count_u16','u16_a'],['hn_u16']),
            helper.make_node('Mul',['var_mod_u16','u16_b'],['hv_u16']),
            helper.make_node('Mul',['nv_mod_u16','u16_c'],['hnv_u16']),
            helper.make_node('Add',['hn_u16','hv_u16'],['h01_raw_u16']),
            helper.make_node('Mod',['h01_raw_u16','u16_mod'],['h01_u16']),
            helper.make_node('Add',['h01_u16','hnv_u16'],['hash_raw_u16']),
            helper.make_node('Mod',['hash_raw_u16','u16_mod'],['hash_idx_u16']),
            helper.make_node('Cast',['hash_idx_u16'],['hash_idx'],to=TensorProto.INT32),
            helper.make_node('Div',['hash_idx','pack_four_i32'],['hash_word_idx']),
            helper.make_node('Mod',['hash_idx','pack_four_i32'],['hash_byte_idx']),
            helper.make_node('Mul',['hash_byte_idx','pack_eight_i32'],['hash_shift_i32']),
            helper.make_node('Cast',['hash_shift_i32'],['hash_shift_u32'],to=TensorProto.UINT32),
            helper.make_node('Gather',['u16_hash_packed','hash_word_idx'],['hash_word_u32'],axis=0),
            helper.make_node('BitShift',['hash_word_u32','hash_shift_u32'],['hash_code_u32'],direction='RIGHT'),
            helper.make_node('Cast',['hash_code_u32'],['code_pre'],to=TensorProto.UINT8),
        ])
    elif out in drop:continue
    else:rebuilt.append(n)
del g.node[:];g.node.extend(rebuilt)
used={x for n in g.node for x in n.input}
for init in list(g.initializer):
    if init.name not in used:g.initializer.remove(init)
del g.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
fixed={'packed_grid':(TensorProto.INT32,[11,11]),'color_grid':(TensorProto.UINT8,[11,11]),'padded_color':(TensorProto.UINT8,[30,30])}
keep=[v for v in m.graph.value_info if v.name not in fixed];del m.graph.value_info[:];m.graph.value_info.extend(keep)
m.graph.value_info.extend(helper.make_tensor_value_info(k,t,s) for k,(t,s) in fixed.items())
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
