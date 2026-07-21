#!/usr/bin/env python3
"""Probe whether signed simplex correlation is sufficient without exact delta."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE=Path(__file__).resolve().parent
roots=np.array([[1.,0.],[-.5,np.sqrt(3.)/2],[-.5,-np.sqrt(3.)/2]],np.float32)
P=np.zeros((2,30,2),np.float32)
for r in range(9):
 a,p=divmod(r,3); P[0,r]=roots[a]; P[1,r]=roots[p]
v=np.array([2.]+[-1.]*9,np.float32)
pick=np.array([0.,1.],np.float32)
node=helper.make_node('Einsum',['input','input','v','v','P','P','P','P','pick'],['output'],
 equation='ncab,ndpq,c,d,tri,zpi,tsj,zqj,z->ncrs')
g=helper.make_graph([node],'task001_linear_simplex132',
 [helper.make_tensor_value_info('input',TensorProto.FLOAT,[1,10,30,30])],
 [helper.make_tensor_value_info('output',TensorProto.FLOAT,[1,10,30,30])],
 [numpy_helper.from_array(v,'v'),numpy_helper.from_array(P,'P'),numpy_helper.from_array(pick,'pick')])
m=helper.make_model(g,opset_imports=[helper.make_opsetid('',13)],ir_version=8)
onnx.checker.check_model(m,full_check=True); onnx.save(m,HERE/'task001_linear_simplex132.onnx')
