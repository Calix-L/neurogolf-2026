#!/usr/bin/env python3
"""Add an offset 2x2 partition to recover components crossing block boundaries."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
R=Path(__file__).resolve().parent;m=onnx.load(R/'datasets/zealous9230_neurogolf7300/submission7300+/task330.onnx');ns=[]
for n in m.graph.node:
 if n.output and n.output[0]=='V':
  n0=onnx.NodeProto();n0.CopyFrom(n);n0.output[0]='V0';ns.append(n0)
  ns += [
   helper.make_node('MaxPool',['lab3'],['s_lab'],kernel_shape=[2,2],strides=[2,2],pads=[1,1,1,1]),
   helper.make_node('QLinearConv',['mask_u','q_scale','q_zero','ones2x2_u','q_scale','q_zero','q_scale','q_zero'],['s_cnt'],kernel_shape=[2,2],strides=[2,2],pads=[1,1,1,1]),
   helper.make_node('Flatten',['s_lab'],['s_idx_u'],axis=1),helper.make_node('Cast',['s_idx_u'],['s_idx'],to=onnx.TensorProto.INT32),helper.make_node('Flatten',['s_cnt'],['s_cntf'],axis=1),
   helper.make_node('ScatterElements',['hist0','s_idx','s_cntf'],['s_hist'],axis=1,reduction='add'),helper.make_node('Equal',['s_hist','six_u'],['s_is6']),helper.make_node('Where',['s_is6','six_u','one_u'],['s_clab']),helper.make_node('GatherElements',['s_clab','s_idx'],['s_bcolor'],axis=1),helper.make_node('Reshape',['s_bcolor','shp66'],['s_b2']),helper.make_node('Resize',['s_b2','','scales'],['s_up'],coordinate_transformation_mode='asymmetric',mode='nearest',nearest_mode='floor'),helper.make_node('Slice',['s_up','s_st','s_en','s_ax'],['s_core']),helper.make_node('Mul',['mask_u','s_core'],['s_V']),helper.make_node('Max',['V0','s_V'],['V'])]
 else:ns.append(n)
del m.graph.node[:];m.graph.node.extend(ns);m.graph.initializer.extend([numpy_helper.from_array(np.array([6,6],np.int64),'shp66'),numpy_helper.from_array(np.array([1,1],np.int64),'s_st'),numpy_helper.from_array(np.array([11,11],np.int64),'s_en'),numpy_helper.from_array(np.array([0,1],np.int64),'s_ax')]);del m.graph.value_info[:];m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);o=R/'solvers_agent_task330_repair';o.mkdir(exist_ok=True);onnx.save(m,o/'task330_shifted_blocks.onnx')
