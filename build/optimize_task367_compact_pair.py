#!/usr/bin/env python3
"""Extract one float channel then reconstruct task367's bool color pair."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v93/task367.onnx');out=R/'solvers_agent_task367_global';out.mkdir(exist_ok=True);ns=[]
for n in m.graph.node:
 if n.output and n.output[0]=='v_sl':
  ns.append(helper.make_node('Slice',['input','st4','en4','ax4'],['v_sl']))
 elif n.output and n.output[0]=='v_u8':
  ns.append(helper.make_node('Cast',['v_sl'],['bg_u8'],to=onnx.TensorProto.UINT8))
  ns.append(helper.make_node('Sub',['one_u8','bg_u8'],['fg_u8']))
  ns.append(helper.make_node('Concat',['bg_u8','fg_u8'],['v_u8'],axis=1))
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns)
for i in range(len(m.graph.initializer)-1,-1,-1):
 if m.graph.initializer[i].name in {'st3','en3','ax3','sp3'}:del m.graph.initializer[i]
m.graph.initializer.extend([
 numpy_helper.from_array(np.array([0,0,0,0],np.int64),'st4'),numpy_helper.from_array(np.array([1,1,20,20],np.int64),'en4'),numpy_helper.from_array(np.array([0,1,2,3],np.int64),'ax4'),numpy_helper.from_array(np.array(1,np.uint8),'one_u8')])
del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,out/'task367_compact_pair.onnx')
