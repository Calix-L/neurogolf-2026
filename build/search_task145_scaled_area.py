#!/usr/bin/env python3
"""Search overflow-safe approximate uint8 area ranks for task145 fixed data."""
from pathlib import Path
import numpy as np, onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;src=R/'tmp_v93/task145.onnx';out=R/'solvers_agent_task145_scaled';out.mkdir(exist_ok=True)
for dw in range(1,6):
 for dh in range(1,6):
  if dw==dh==1:continue
  m=onnx.load(src);ns=[]
  for n in m.graph.node:
   o=n.output[0] if n.output else ''
   if o=='neg_width':
    ns.append(helper.make_node('Sub',['twenty_u8','lr_sum_u8'],['width_raw']))
    if dw>1:
     ns.append(helper.make_node('Add',['width_raw',f'm{dw}'],['width_round']))
     ns.append(helper.make_node('Div',['width_round',f'd{dw}'],['neg_width']))
    else:ns.append(helper.make_node('Identity',['width_raw'],['neg_width']))
   elif o=='neg_height':
    ns.append(helper.make_node('Sub',['twenty_u8','ud_sum_u8'],['height_raw']))
    if dh>1:
     ns.append(helper.make_node('Add',['height_raw',f'm{dh}'],['height_round']))
     ns.append(helper.make_node('Div',['height_round',f'd{dh}'],['neg_height']))
    else:ns.append(helper.make_node('Identity',['height_raw'],['neg_height']))
   else:ns.append(n)
  del m.graph.node[:];m.graph.node.extend(ns)
  for i in range(len(m.graph.initializer)-1,-1,-1):
   if m.graph.initializer[i].name=='scale_f16':del m.graph.initializer[i]
  for d in set((dw,dh))-{1}:
   m.graph.initializer.append(numpy_helper.from_array(np.array(d,np.uint8),f'd{d}'))
   m.graph.initializer.append(numpy_helper.from_array(np.array(d-1,np.uint8),f'm{d}'))
  del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,out/f'task145_scaled_{dw}_{dh}.onnx')
