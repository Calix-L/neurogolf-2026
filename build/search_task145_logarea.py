#!/usr/bin/env python3
"""Build uint8 log-area ranking variants for task145."""
from pathlib import Path
import math
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parent
src=ROOT/'tmp_v93/task145.onnx'; out=ROOT/'solvers_agent_task145_logarea';out.mkdir(exist_ok=True)
for scale in range(1,43):
 m=onnx.load(src);nodes=[]
 for n in m.graph.node:
  o=n.output[0] if n.output else ''
  if o=='neg_width': nodes += [helper.make_node('Sub',['twenty_u8','lr_sum_u8'],['width_u8']),helper.make_node('Gather',['log_lut','width_u8'],['neg_width'],axis=0)]
  elif o=='neg_height': nodes += [helper.make_node('Sub',['twenty_u8','ud_sum_u8'],['height_u8']),helper.make_node('Gather',['log_lut','height_u8'],['neg_height'],axis=0)]
  elif o=='area': nodes.append(helper.make_node('Add',['neg_width','neg_height'],['area']))
  else:nodes.append(n)
 del m.graph.node[:];m.graph.node.extend(nodes)
 for i in range(len(m.graph.initializer)-1,-1,-1):
  if m.graph.initializer[i].name=='scale_f16':del m.graph.initializer[i]
 lut=np.array([0]+[round(scale*math.log(x)) for x in range(1,21)],np.uint8)
 m.graph.initializer.append(numpy_helper.from_array(lut,'log_lut'));del m.graph.value_info[:]
 m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,out/f'task145_logarea_k{scale}.onnx')
