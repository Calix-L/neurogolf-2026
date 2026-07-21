#!/usr/bin/env python3
"""Compress task161's exact last-row/last-column boundary masks with OneHot."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper,TensorProto
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v94/task161.onnx');ns=[]
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o=='last_r_b':ns.append(helper.make_node('Cast',['last_r'],['last_r_i64'],to=TensorProto.INT64))
 elif o=='last_c_b':ns.append(helper.make_node('Cast',['last_c'],['last_c_i64'],to=TensorProto.INT64))
 elif o=='last_r_f':ns.append(helper.make_node('OneHot',['last_r_i64','depth30','ohvals'],['last_r_f'],axis=-1))
 elif o=='last_c_f':ns.append(helper.make_node('OneHot',['last_c_i64','depth30','ohvals'],['last_c_f'],axis=-1))
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns)
for i in range(len(m.graph.initializer)-1,-1,-1):
 if m.graph.initializer[i].name=='idx30':del m.graph.initializer[i]
m.graph.initializer.extend([numpy_helper.from_array(np.array(30,np.int64),'depth30'),numpy_helper.from_array(np.array([0,1],np.float32),'ohvals')]);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task161_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task161_exact_onehot_boundary.onnx')
