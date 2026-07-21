#!/usr/bin/env python3
"""Compute task174 bbox extrema with INT8 Where/ReduceMin/Max."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper,TensorProto
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v98/task174.onnx');drop={'cx','ru','right','cxr','lu','lrev','rx','bu','bot','rxr','tu','trev','left','top'};ns=[];done=False
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o in drop:
  if not done:
   for src,pfx,lo,hi in [('colpres','c','left','right'),('rowpres','r','top','bot')]:
    ns += [helper.make_node('Cast',[src],[pfx+'b'],to=TensorProto.BOOL),helper.make_node('Where',[pfx+'b','coord_i8','ten_i8'],[pfx+'minv']),helper.make_node('ReduceMin',[pfx+'minv'],[pfx+'min8'],axes=[2],keepdims=0),helper.make_node('Where',[pfx+'b','coord_i8','zero_i8'],[pfx+'maxv']),helper.make_node('ReduceMax',[pfx+'maxv'],[pfx+'max8'],axes=[2],keepdims=0),helper.make_node('Cast',[pfx+'min8'],[lo],to=TensorProto.INT32),helper.make_node('Cast',[pfx+'max8'],[hi],to=TensorProto.INT32)]
   done=True
  continue
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns)
for i in range(len(m.graph.initializer)-1,-1,-1):
 if m.graph.initializer[i].name in {'xidxf','xrevf'}:del m.graph.initializer[i]
m.graph.initializer.extend([numpy_helper.from_array(np.arange(10,dtype=np.uint8),'coord_i8'),numpy_helper.from_array(np.array(10,np.uint8),'ten_i8'),numpy_helper.from_array(np.array(0,np.uint8),'zero_i8')]);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task174_fast';o.mkdir(exist_ok=True);onnx.save(m,o/'task174_i8_extrema.onnx')
