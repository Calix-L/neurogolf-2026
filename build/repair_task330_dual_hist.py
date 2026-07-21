#!/usr/bin/env python3
"""Fuse two offset block histograms before task330's existing decode."""
from pathlib import Path
import onnx
from onnx import helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'datasets/zealous9230_neurogolf7300/submission7300+/task330.onnx');ns=[]
for n in m.graph.node:
 if n.output and n.output[0]=='hist':
  n0=onnx.NodeProto();n0.CopyFrom(n);n0.output[0]='hist_a';ns.append(n0)
  ns += [helper.make_node('MaxPool',['lab3'],['s_lab'],kernel_shape=[2,2],strides=[2,2],pads=[1,1,1,1]),helper.make_node('QLinearConv',['mask_u','q_scale','q_zero','ones2x2_u','q_scale','q_zero','q_scale','q_zero'],['s_cnt'],kernel_shape=[2,2],strides=[2,2],pads=[1,1,1,1]),helper.make_node('Flatten',['s_lab'],['s_idx_u'],axis=1),helper.make_node('Cast',['s_idx_u'],['s_idx'],to=onnx.TensorProto.INT32),helper.make_node('Flatten',['s_cnt'],['s_cntf'],axis=1),helper.make_node('ScatterElements',['hist0','s_idx','s_cntf'],['hist_b'],axis=1,reduction='add'),helper.make_node('Max',['hist_a','hist_b'],['hist'])]
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task330_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task330_dual_hist.onnx')
