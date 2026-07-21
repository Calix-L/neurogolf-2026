#!/usr/bin/env python3
"""Search mild density corrections to task355's exact effective-count score."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;o=R/'solvers_agent_task355_repair/corrections';o.mkdir(parents=True,exist_ok=True)
for k in [.25,.5,.75,1.,1.5,2.,3.,4.]:
 m=onnx.load(R/'tmp_v94/task355.onnx');ns=[]
 for n in m.graph.node:
  if n.output and n.output[0]=='Widx':ns += [helper.make_node('Mul',['nm','nm'],['nm2']),helper.make_node('Max',['cnt','one'],['cntc']),helper.make_node('Div',['nm2','cntc'],['corr0']),helper.make_node('Mul',['corr0','K'],['corr']),helper.make_node('Add',['nm','corr'],['score']),helper.make_node('ArgMax',['score'],['Widx'],axis=1,keepdims=0)]
  else:ns.append(n)
 del m.graph.node[:];m.graph.node.extend(ns);m.graph.initializer.append(numpy_helper.from_array(np.array(k,np.float32),'K'));del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,o/f'task355_corr_{str(k).replace(".","p")}.onnx')
