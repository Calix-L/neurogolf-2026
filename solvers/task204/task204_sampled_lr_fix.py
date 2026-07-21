#!/usr/bin/env python3
"""Fix sampled-LR's adjacent-side false square with top/bottom probes."""
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task204_sampled_lr_fix.onnx'
m=onnx.load(ROOT/'tmp_v98/task204.onnx')
# All effective extents equal the original square size.
spec={5:(5,3,1,2),7:(4,4,2,2),9:(3,3,4,4),10:(4,4,3,3)}
for item in m.graph.initializer:
 if item.name.startswith('dw_') and int(item.name.split('_')[1]) in spec:
  size=int(item.name.split('_')[1]);kh,kw,_,_=spec[size]
  a=np.ones((1,1,kh,kw),np.uint8);a[:,:,1:-1,1:-1]=0
  item.CopyFrom(numpy_helper.from_array(a,item.name))
 elif item.name.startswith('dws_') and int(item.name.split('_')[1]) in spec:
  size=int(item.name.split('_')[1]);kh,kw,_,_=spec[size];samples=2*kh+2*kw-4
  item.CopyFrom(numpy_helper.from_array(np.array([1/(2*samples-1)],np.float32),item.name))
nodes=[]
for n in m.graph.node:
 if n.op_type=='QLinearConv' and n.output and n.output[0].startswith('anchor_'):
  size=int(n.output[0].split('_')[1])
  if size in spec:
   kh,kw,dh,dw=spec[size]
   for a in n.attribute:
    if a.name=='kernel_shape':a.ints[:]=[kh,kw]
   n.attribute.extend([onnx.helper.make_attribute('dilations',[dh,dw])])
  if size in {5,7,10}:n.input[4]='dws_4'
  elif size==9:n.input[4]='dws_3'
 if n.op_type=='Pad':
  # constant_value is optional and defaults to zero.
  n.input[:]=n.input[:2]
 nodes.append(n)
del m.graph.node[:];m.graph.node.extend(nodes)
del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
