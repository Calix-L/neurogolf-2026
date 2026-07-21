#!/usr/bin/env python3
"""Use exact-extent sampled perimeter kernels where n-1 is composite."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task204_sampled_perimeter.onnx'
m=onnx.load(ROOT/'tmp_v98/task204.onnx')
# size -> (small kernel side, dilation)
spec={5:(3,2),7:(4,2),9:(3,4),10:(4,3)}
for item in m.graph.initializer:
    if not item.name.startswith('dw_'):continue
    size=int(item.name.split('_')[1])
    if size not in spec:continue
    k,_=spec[size];a=np.ones((1,1,k,k),np.uint8);a[:,:,1:-1,1:-1]=0
    item.CopyFrom(numpy_helper.from_array(a,item.name))
for item in m.graph.initializer:
    if not item.name.startswith('dws_'):continue
    size=int(item.name.split('_')[1])
    if size not in spec:continue
    k,_=spec[size];border=4*k-4
    item.CopyFrom(numpy_helper.from_array(np.array([1/(2*border-1)],np.float32),item.name))
for n in m.graph.node:
    if n.op_type!='QLinearConv' or not n.output or not n.output[0].startswith('anchor_'):continue
    size=int(n.output[0].split('_')[1])
    if size not in spec:continue
    k,d=spec[size]
    for a in n.attribute:
        if a.name=='kernel_shape':a.ints[:]=[k,k]
    n.attribute.extend([onnx.helper.make_attribute('dilations',[d,d])])
del m.graph.value_info[:];onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
