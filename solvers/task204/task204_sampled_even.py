#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
common={5:(5,3,1,2,'perim'),7:(4,4,2,2,'perim'),10:(4,4,3,3,'perim')}
for tag,even in [
 ('tb',{4:(2,4,3,1,'all'),6:(2,6,5,1,'all'),8:(2,8,7,1,'all')}),
 ('lr',{4:(4,2,1,3,'all'),6:(6,2,1,5,'all'),8:(8,2,1,7,'all')}),
]:
 spec={**common,**even};m=onnx.load(ROOT/'tmp_v98/task204.onnx')
 samples={}
 for item in m.graph.initializer:
  if item.name.startswith('dw_') and int(item.name.split('_')[1]) in spec:
   size=int(item.name.split('_')[1]);kh,kw,_,_,mode=spec[size];a=np.ones((1,1,kh,kw),np.uint8)
   if mode=='perim':a[:,:,1:-1,1:-1]=0
   samples[size]=int(a.sum());item.CopyFrom(numpy_helper.from_array(a,item.name))
 for n in m.graph.node:
  if n.op_type!='QLinearConv' or not n.output or not n.output[0].startswith('anchor_'):continue
  size=int(n.output[0].split('_')[1])
  if size not in spec:continue
  kh,kw,dh,dw,_=spec[size]
  for a in n.attribute:
   if a.name=='kernel_shape':a.ints[:]=[kh,kw]
  n.attribute.extend([onnx.helper.make_attribute('dilations',[dh,dw])])
  # Reuse the existing scale having the same sample threshold.
  n.input[4]={8:'dws_3',12:'dws_4',16:'dws_5'}[samples[size]]
 del m.graph.value_info[:]
 used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used]
 del m.graph.initializer[:];m.graph.initializer.extend(keep)
 p=OUT/f'task204_sampled_even_{tag}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
