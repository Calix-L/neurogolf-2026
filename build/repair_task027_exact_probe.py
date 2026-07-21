#!/usr/bin/env python3
"""Replace task027's centroid offset heuristic with exact sparse probes."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'datasets/zealous9230_neurogolf7300/submission7300+/task027.onnx');ns=[]
for n in m.graph.node:
 o=n.output[0] if n.output else ''
 if o=='score':
  ns += [helper.make_node('Slice',['input','ts','te','ax4s'],['top']),helper.make_node('ReduceSum',['top','ax4r'],['top_sum'],keepdims=0),helper.make_node('Slice',['input','ls','le','ax4s'],['low']),helper.make_node('ReduceSum',['low','ax4r'],['low_sum'],keepdims=0)]
 elif o=='cond':ns.append(helper.make_node('Greater',['low_sum','top_sum'],['cond']))
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns)
for i in range(len(m.graph.initializer)-1,-1,-1):
 if m.graph.initializer[i].name in {'sel','rw','thr'}:del m.graph.initializer[i]
for name,a in [('ts',[0,1,1,5]),('te',[1,2,4,6]),('ls',[0,1,5,6]),('le',[1,2,6,10]),('ax4s',[0,1,2,3])]:m.graph.initializer.append(numpy_helper.from_array(np.array(a,np.int32),name))
m.graph.initializer.append(numpy_helper.from_array(np.array([0,1,2,3],np.int64),'ax4r'))
m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task027_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task027_exact_probe.onnx')
