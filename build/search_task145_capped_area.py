#!/usr/bin/env python3
"""Search compact capped uint8 area ranks for task145."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;src=R/'tmp_v93/task145.onnx';out=R/'solvers_agent_task145_capped';out.mkdir(exist_ok=True)
for cw in range(2,16):
 for ch in range(2,16):
  m=onnx.load(src);ns=[]
  for n in m.graph.node:
   o=n.output[0] if n.output else ''
   if o=='neg_width':ns += [helper.make_node('Sub',['twenty_u8','lr_sum_u8'],['width_raw']),helper.make_node('Min',['width_raw',f'c{cw}'],['neg_width'])]
   elif o=='neg_height':ns += [helper.make_node('Sub',['twenty_u8','ud_sum_u8'],['height_raw']),helper.make_node('Min',['height_raw',f'c{ch}'],['neg_height'])]
   else:ns.append(n)
  del m.graph.node[:];m.graph.node.extend(ns)
  for i in range(len(m.graph.initializer)-1,-1,-1):
   if m.graph.initializer[i].name=='scale_f16':del m.graph.initializer[i]
  for c in set((cw,ch)):m.graph.initializer.append(numpy_helper.from_array(np.array(c,np.uint8),f'c{c}'))
  del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,out/f'task145_cap_{cw}_{ch}.onnx')
