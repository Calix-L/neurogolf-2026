#!/usr/bin/env python3
"""Replace dense hollow-square kernels with dilated four-corner kernels."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task204_corner_dilated.onnx';OUT.parent.mkdir(exist_ok=True)
m=onnx.load(ROOT/'tmp_v98/task204.onnx')
for item in m.graph.initializer:
    if item.name.startswith('dw_'):
        item.CopyFrom(numpy_helper.from_array(np.ones((1,1,2,2),np.uint8),item.name))
    elif item.name.startswith('dws_'):
        item.CopyFrom(numpy_helper.from_array(np.array([1/7],np.float32),item.name))
for n in m.graph.node:
    if n.op_type!='QLinearConv' or not n.output or not n.output[0].startswith('anchor_'):continue
    size=int(n.output[0].split('_')[1])
    # Replace the dense kernel_shape and add its equivalent effective extent.
    for a in n.attribute:
        if a.name=='kernel_shape':a.ints[:]=[2,2]
    n.attribute.extend([onnx.helper.make_attribute('dilations',[size-1,size-1])])
del m.graph.value_info[:]
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
