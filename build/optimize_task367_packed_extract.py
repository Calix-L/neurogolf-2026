#!/usr/bin/env python3
"""Pack task367 color extraction into one scalar Conv plus broadcast Equal."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper,TensorProto
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v93/task367.onnx');out=R/'solvers_agent_task367_global';out.mkdir(exist_ok=True);ns=[]
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o=='v_sl':ns.append(helper.make_node('Conv',['input','Wcode'],['code_f'],pads=[0,0,-10,-10]))
 elif o=='v_u8':
  ns.append(helper.make_node('Equal',['code_f','codes'],['pair_b']))
  ns.append(helper.make_node('Cast',['pair_b'],['v_u8'],to=TensorProto.UINT8))
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns)
for i in range(len(m.graph.initializer)-1,-1,-1):
 if m.graph.initializer[i].name in {'st3','en3','ax3','sp3'}:del m.graph.initializer[i]
W=np.zeros((1,10,1,1),np.float32);W[0,0]=1;W[0,5]=2
m.graph.initializer.extend([numpy_helper.from_array(W,'Wcode'),numpy_helper.from_array(np.array([1,2],np.float32).reshape(1,2,1,1),'codes')]);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,out/'task367_packed_extract.onnx')
