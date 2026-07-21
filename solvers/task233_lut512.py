#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task233_lut512.onnx'
m=onnx.load(ROOT/'tmp_v92/task233.onnx')
for x in m.graph.initializer:
 if x.name=='zero513':x.CopyFrom(numpy_helper.from_array(np.zeros(512,np.uint8),'zero513'))
 elif x.name=='inactive_idx_i32':x.CopyFrom(numpy_helper.from_array(np.array(0,np.int32),'inactive_idx_i32'))
for n in m.graph.node:
 if n.op_type=='ScatterElements' and n.output and n.output[0] in {'color_lut','rank_lut'}:
  for a in n.attribute:
   if a.name=='reduction':a.s=b'max'
for v in m.graph.value_info:
 if v.name in {'color_lut','rank_lut'}:
  v.type.tensor_type.shape.dim[0].dim_value=512
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
