#!/usr/bin/env python3
"""Repair zealous task161 by requiring the laser color's four endpoints."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;src=R/'datasets/zealous9230_neurogolf7300/submission7300+/task161.onnx';m=onnx.load(src);ns=[]
for n in m.graph.node:
 if n.output and n.output[0]=='selC':
  ns += [helper.make_node('Equal',['gp','two'],['interior2']),helper.make_node('Einsum',['input'],['ct'],equation='bkrc->bk'),helper.make_node('Equal',['ct','four'],['total4']),helper.make_node('And',['interior2','total4'],['selC'])]
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns);m.graph.initializer.append(numpy_helper.from_array(np.array(4,np.float32),'four'));del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task161_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task161_count4.onnx')
