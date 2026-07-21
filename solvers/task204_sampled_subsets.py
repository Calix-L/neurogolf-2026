#!/usr/bin/env python3
from pathlib import Path
import itertools
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'sampled_subsets';OUT.mkdir(exist_ok=True)
spec={5:(3,2),7:(4,2),9:(3,4),10:(4,3)}
for cnt in range(1,5):
 for ss in itertools.combinations(spec,cnt):
  m=onnx.load(ROOT/'tmp_v98/task204.onnx')
  for item in m.graph.initializer:
   if item.name.startswith('dw_') and int(item.name.split('_')[1]) in ss:
    size=int(item.name.split('_')[1]);k,_=spec[size];a=np.ones((1,1,k,k),np.uint8);a[:,:,1:-1,1:-1]=0;item.CopyFrom(numpy_helper.from_array(a,item.name))
   elif item.name.startswith('dws_') and int(item.name.split('_')[1]) in ss:
    size=int(item.name.split('_')[1]);k,_=spec[size];item.CopyFrom(numpy_helper.from_array(np.array([1/(8*k-9)],np.float32),item.name))
  for n in m.graph.node:
   if n.op_type=='QLinearConv' and n.output and n.output[0].startswith('anchor_'):
    size=int(n.output[0].split('_')[1])
    if size in ss:
     k,d=spec[size]
     for a in n.attribute:
      if a.name=='kernel_shape':a.ints[:]=[k,k]
     n.attribute.extend([onnx.helper.make_attribute('dilations',[d,d])])
  del m.graph.value_info[:];p=OUT/('task204_sample_'+'_'.join(map(str,ss))+'.onnx');onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
