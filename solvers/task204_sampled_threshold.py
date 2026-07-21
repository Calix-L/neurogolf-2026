#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
base={7:(4,4,2,2),9:(3,3,4,4),10:(4,4,3,3)}
for tag,s5 in [('tb',(2,5,4,1)),('lr',(5,2,1,4))]:
 spec={5:s5,**base};m=onnx.load(ROOT/'tmp_v98/task204.onnx')
 for item in m.graph.initializer:
  if item.name.startswith('dw_') and int(item.name.split('_')[1]) in spec:
   size=int(item.name.split('_')[1]);kh,kw,_,_=spec[size]
   if size==5:a=np.ones((1,1,kh,kw),np.uint8)
   else:a=np.ones((1,1,kh,kw),np.uint8);a[:,:,1:-1,1:-1]=0
   item.CopyFrom(numpy_helper.from_array(a,item.name))
  elif item.name.startswith('dws_') and int(item.name.split('_')[1]) in spec:
   size=int(item.name.split('_')[1]);kh,kw,_,_=spec[size]
   samples=kh*kw if size==5 else 2*kh+2*kw-4
   item.CopyFrom(numpy_helper.from_array(np.array([1/(2*samples-1)],np.float32),item.name))
 for n in m.graph.node:
  if n.op_type!='QLinearConv' or not n.output or not n.output[0].startswith('anchor_'):continue
  size=int(n.output[0].split('_')[1])
  if size not in spec:continue
  kh,kw,dh,dw=spec[size]
  for a in n.attribute:
   if a.name=='kernel_shape':a.ints[:]=[kh,kw]
  n.attribute.extend([onnx.helper.make_attribute('dilations',[dh,dw])])
 del m.graph.value_info[:];p=OUT/f'task204_sampled_{tag}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
