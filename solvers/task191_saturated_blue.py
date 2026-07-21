#!/usr/bin/env python3
"""Saturate any painted border count and decode 255 directly as blue."""
from pathlib import Path
import numpy as np,onnx
from onnx import numpy_helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v92/task191.onnx');g=m.graph;del g.value_info[:]
paint=next(n for n in g.node if n.output and n.output[0]=='paint_u8_q')
g.initializer.append(numpy_helper.from_array(np.array(1/255,np.float32),'paint_sat_scale'))
paint.input[6]='paint_sat_scale'
clamp=next(n for n in g.node if n.output and n.output[0]=='blue_u8');g.node.remove(clamp)
for n in g.node:
 for i,x in enumerate(n.input):
  if x=='blue_u8':n.input[i]='paint_u8_q'
ci=next(x for x in g.initializer if x.name=='col_idx_i8');a=numpy_helper.to_array(ci).copy();a.reshape(-1)[1]=255
i=list(g.initializer).index(ci);del g.initializer[i];g.initializer.insert(i,numpy_helper.from_array(a,'col_idx_i8'))
used={x for n in g.node for x in n.input}
for x in list(g.initializer):
 if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task191_saturated_blue.onnx';onnx.save(m,p);print(p)
