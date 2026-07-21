#!/usr/bin/env python3
"""Correct effective-hole undercount by ranking squared estimate per area."""
from pathlib import Path
import onnx
from onnx import helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'tmp_v94/task355.onnx');ns=[]
for n in m.graph.node:
 if n.output and n.output[0]=='Widx':
  ns += [helper.make_node('Mul',['nm','nm'],['nm2']),helper.make_node('Max',['cnt','one'],['cntc']),helper.make_node('Div',['nm2','cntc'],['density']),helper.make_node('ArgMax',['density'],['Widx'],axis=1,keepdims=0)]
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task355_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task355_density.onnx')
