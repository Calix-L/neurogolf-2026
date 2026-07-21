#!/usr/bin/env python3
"""Encode task349 widths from exact row endpoints instead of raw later pixels."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper,numpy_helper

ROOT=Path(__file__).resolve().parents[1];SRC=ROOT/'tmp_v98/task349.onnx'
OUT=Path(__file__).resolve().parent/'task349_endpoint_two_group.onnx'
m=onnx.load(SRC);g=m.graph

# First produce exact left/right boundary bits at each maroon row.
bw=np.zeros((2,1,1,3),np.int8)
bw[0,0,0]=[-2,1,0];bw[1,0,0]=[0,1,-2]

groups=((0,1,2),(3,4));codes=(1,11,121)
dw=np.zeros((2,2,1,10),np.int8);db=np.full(2,-127,np.int32)
for gi,levels in enumerate(groups):
 dw[gi,0,0,0]=127 # gate: without a left endpoint all legal sums stay <=127
 for local,level in enumerate(levels):dw[gi,1,0,2*(level+1)-1]=codes[local]
# A farther-group endpoint is valid only when no nearer legal endpoint exists.
for level in groups[0]:dw[1,1,0,2*(level+1)-1]=-128

old=numpy_helper.to_array(next(t for t in g.initializer if t.name=='halo_weight_i8'))[0]!=0
hw=np.zeros((1,2,11,20),np.int8)
for gi,levels in enumerate(groups):
 inv=(121,11,1)
 for y in range(11):
  for x in range(20):
   present=[j for j,l in enumerate(levels) if old[l,y,x]]
   if present:hw[0,gi,y,x]=inv[min(present)]

remove={'h_kernel_combined_i8','h_bias_combined_i32','halo_weight_i8'}
keep=[t for t in g.initializer if t.name not in remove]
keep += [numpy_helper.from_array(bw,'endpoint_w'),numpy_helper.from_array(dw,'endpoint_code_w'),
         numpy_helper.from_array(db,'endpoint_code_b'),numpy_helper.from_array(hw,'endpoint_halo_w'),
         numpy_helper.from_array(np.array([-118],np.int32),'endpoint_halo_b')]
del g.initializer[:];g.initializer.extend(keep)
old_detector=next(i for i,n in enumerate(g.node) if n.output==['h_pos_u8'])
old_halo=next(i for i,n in enumerate(g.node) if n.output==['halo_u8'])
nodes=list(g.node);nodes[old_detector:old_halo+1]=[
 helper.make_node('QLinearConv',['ch9_u8','q349_scale','q349_x_zero_u8','endpoint_w','q349_scale','q349_w_zero_i8','q349_scale','q349_x_zero_u8'],['endpoints'],kernel_shape=[1,3],pads=[0,1,0,1]),
 helper.make_node('QLinearConv',['endpoints','q349_scale','q349_x_zero_u8','endpoint_code_w','q349_scale','q349_w_zero_i8','q349_scale','q349_x_zero_u8','endpoint_code_b'],['width_codes'],kernel_shape=[1,10],pads=[0,0,0,9]),
 helper.make_node('QLinearConv',['width_codes','q349_scale','q349_x_zero_u8','endpoint_halo_w','q349_scale','q349_w_zero_i8','q349_scale','q349_x_zero_u8','endpoint_halo_b'],['halo_u8'],kernel_shape=[11,20],pads=[5,14,5,5]),
]
del g.node[:];g.node.extend(nodes);del g.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True)
onnx.save(m,OUT);print(OUT)
