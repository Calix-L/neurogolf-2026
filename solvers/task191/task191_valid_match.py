#!/usr/bin/env python3
"""Use valid first correlation and move its padding to the paint correlation."""
from pathlib import Path
import onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v92/task191.onnx');g=m.graph;del g.value_info[:]
match=next(n for n in g.node if n.output and n.output[0]=='valid_u8_q')
paint=next(n for n in g.node if n.output and n.output[0]=='paint_u8_q')
for n,pads in ((match,[1,1,1,1]),(paint,[3,3,3,3])):
 for a in n.attribute:
  if a.name=='pads':a.ints[:]=pads
onnx.checker.check_model(m,full_check=True)
p=HERE/'task191_pad1_match.onnx';onnx.save(m,p);print(p)
