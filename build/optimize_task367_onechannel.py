#!/usr/bin/env python3
"""Collapse task367's redundant [background, foreground] one-hot pair."""
from pathlib import Path
import numpy as np, onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v93/task367.onnx');out=R/'solvers_agent_task367_global';out.mkdir(exist_ok=True)
# Slice just background channel 0 over the 20x20 core.
for n in m.graph.node:
 if n.output and n.output[0]=='v_sl':
  n.input[:]=['input','st4','en4','ax4']
 if n.output and n.output[0]=='v_z':
  n.op_type='Identity';n.input[:]=['v_u8'];del n.attribute[:]
for i in range(len(m.graph.initializer)-1,-1,-1):
 if m.graph.initializer[i].name in {'st3','en3','ax3','sp3','st1','en1'}:del m.graph.initializer[i]
m.graph.initializer.extend([
 numpy_helper.from_array(np.array([0,0,0,0],np.int64),'st4'),
 numpy_helper.from_array(np.array([1,1,20,20],np.int64),'en4'),
 numpy_helper.from_array(np.array([0,1,2,3],np.int64),'ax4')])
def replace(name,a):
 for i,z in enumerate(m.graph.initializer):
  if z.name==name:m.graph.initializer[i].CopyFrom(numpy_helper.from_array(a,name));return
def arr(name):return numpy_helper.to_array(next(z for z in m.graph.initializer if z.name==name))
W=arr('Wm');B=arr('Bm');replace('Wm',(W[:,0:1]-W[:,1:2]).astype(np.int8));replace('Bm',(B+W[:,1].sum((1,2))).astype(np.int32))
replace('Wh',arr('Wh')[:,0:1]);replace('Wv',arr('Wv')[:,0:1])
del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,out/'task367_bg1.onnx')
