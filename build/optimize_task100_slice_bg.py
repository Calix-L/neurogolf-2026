#!/usr/bin/env python3
"""Exclude task100 background from ReduceMax with a compact Slice."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v94/task100.onnx');ns=[]
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o=='score':continue
 elif o=='mx':
  ns.append(helper.make_node('Slice',['area_raw','st1','en10','ax1'],['fg_score']))
  nn=onnx.NodeProto();nn.CopyFrom(n);nn.input[0]='fg_score';ns.append(nn)
 elif o=='sel':
  nn=onnx.NodeProto();nn.CopyFrom(n);nn.input[0]='area_raw';ns.append(nn)
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns)
for i in range(len(m.graph.initializer)-1,-1,-1):
 if m.graph.initializer[i].name=='background_bias':del m.graph.initializer[i]
m.graph.initializer.extend([numpy_helper.from_array(np.array([1],np.int64),'st1'),numpy_helper.from_array(np.array([10],np.int64),'en10'),numpy_helper.from_array(np.array([1],np.int64),'ax1')]);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task100_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task100_exact_slice_bg.onnx')
