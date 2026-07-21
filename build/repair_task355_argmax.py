#!/usr/bin/env python3
"""Resolve task355 score ties with a single exact winner."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper,TensorProto
R=Path(__file__).resolve().parent;m=onnx.load(R/'datasets/zealous9230_neurogolf7300/submission7300+/task355.onnx');ns=[]
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o=='best_score':ns.append(helper.make_node('ArgMax',['class_scores'],['winner_idx'],axis=1,keepdims=0,select_last_index=0))
 elif o=='winner':
  ns.append(helper.make_node('OneHot',['winner_idx','depth10','ohvals'],['winner_f'],axis=1))
  ns.append(helper.make_node('Cast',['winner_f'],['winner'],to=TensorProto.BOOL))
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns);m.graph.initializer.extend([numpy_helper.from_array(np.array(10,np.int64),'depth10'),numpy_helper.from_array(np.array([0,1],np.float32),'ohvals')]);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task355_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task355_argmax.onnx')
