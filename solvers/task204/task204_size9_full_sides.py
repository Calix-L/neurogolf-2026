#!/usr/bin/env python3
"""Use full opposite sides for size9 and one size8 branch."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
# Keep size7 dense: fresh counterexamples showed an exact 5x5 false interior,
# uniquely identifying that sampled branch.  Sizes5/10 remain fixed-safe.
base = {5:(5,3,1,2,"perim"), 10:(4,4,3,3,"perim")}
for o9 in ("tb","lr"):
  for o8 in ("tb","lr"):
    spec=dict(base)
    spec[9]=(2,9,8,1,"all") if o9=="tb" else (9,2,1,8,"all")
    spec[8]=(2,8,7,1,"all") if o8=="tb" else (8,2,1,7,"all")
    m=onnx.load(ROOT/'tmp_v98/task204.onnx'); samples={}
    for x in m.graph.initializer:
      if not x.name.startswith('dw_'): continue
      n=int(x.name.split('_')[1])
      if n not in spec: continue
      kh,kw,_,_,mode=spec[n]; a=np.ones((1,1,kh,kw),np.uint8)
      if mode=='perim': a[:,:,1:-1,1:-1]=0
      samples[n]=int(a.sum()); x.CopyFrom(numpy_helper.from_array(a,x.name))
    # Scales for 16 and 18 exact positive samples.
    m.graph.initializer.extend([
      numpy_helper.from_array(np.asarray([1/31],np.float32),'scale16'),
      numpy_helper.from_array(np.asarray([1/35],np.float32),'scale18')])
    for node in m.graph.node:
      if node.op_type!='QLinearConv' or not node.output or not node.output[0].startswith('anchor_'): continue
      n=int(node.output[0].split('_')[1])
      if n not in spec: continue
      kh,kw,dh,dw,_=spec[n]
      next(a for a in node.attribute if a.name=='kernel_shape').ints[:]=[kh,kw]
      node.attribute.extend([onnx.helper.make_attribute('dilations',[dh,dw])])
      node.input[4]={8:'dws_3',12:'dws_4',16:'scale16',18:'scale18'}[samples[n]]
    for node in m.graph.node:
      if node.op_type=='Pad': node.input[:]=node.input[:2]
    del m.graph.value_info[:]
    used={x for node in m.graph.node for x in node.input};keep=[x for x in m.graph.initializer if x.name in used]
    del m.graph.initializer[:];m.graph.initializer.extend(keep)
    p=OUT/f'task204_dense7_s9{o9}_s8{o8}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
