#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'corner_individual';OUT.mkdir(exist_ok=True)
for size in [3,4,6,8]:
 m=onnx.load(ROOT/'tmp_v98/task204.onnx')
 for x in m.graph.initializer:
  if x.name==f'dw_{size}':x.CopyFrom(numpy_helper.from_array(np.ones((1,1,2,2),np.uint8),x.name))
  elif x.name==f'dws_{size}':x.CopyFrom(numpy_helper.from_array(np.array([1/7],np.float32),x.name))
 for n in m.graph.node:
  if n.output and n.output[0]==f'anchor_{size}':
   for a in n.attribute:
    if a.name=='kernel_shape':a.ints[:]=[2,2]
   n.attribute.extend([onnx.helper.make_attribute('dilations',[size-1,size-1])])
 del m.graph.value_info[:];p=OUT/f'task204_corner_{size}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
