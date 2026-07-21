#!/usr/bin/env python3
"""Three protected endpoint groups for exact task349 width states."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];SRC=ROOT/'tmp_v98/task349.onnx'
OUT=Path(__file__).resolve().parent/'task349_endpoint_three_group.onnx'
m=onnx.load(SRC);g=m.graph
bw=np.zeros((2,1,1,3),np.int8);bw[0,0,0]=[-2,1,0];bw[1,0,0]=[0,1,-2]
groups=((0,1),(2,3),(4,));codes=(1,126)
dw=np.zeros((3,2,1,10),np.int8);db=np.full(3,-127,np.int32)
for gi,levels in enumerate(groups):
 dw[gi,0,0,0]=127
 for local,level in enumerate(levels):dw[gi,1,0,2*(level+1)-1]=codes[local]
 for earlier in range(levels[0]):dw[gi,1,0,2*(earlier+1)-1]=-128
old=numpy_helper.to_array(next(t for t in g.initializer if t.name=='halo_weight_i8'))[0]!=0
hw=np.zeros((1,3,11,20),np.int8)
for gi,levels in enumerate(groups):
 for y in range(11):
  for x in range(20):
   present=[j for j,l in enumerate(levels) if old[l,y,x]]
   if present:hw[0,gi,y,x]=(126,1)[min(present)]
remove={'h_kernel_combined_i8','h_bias_combined_i32','halo_weight_i8'}
keep=[t for t in g.initializer if t.name not in remove]+[
 numpy_helper.from_array(bw,'ep3_w'),numpy_helper.from_array(dw,'ep3_code_w'),numpy_helper.from_array(db,'ep3_code_b'),
 numpy_helper.from_array(hw,'ep3_halo_w'),numpy_helper.from_array(np.array([-123],np.int32),'ep3_halo_b')]
del g.initializer[:];g.initializer.extend(keep)
i=next(i for i,n in enumerate(g.node) if n.output==['h_pos_u8']);j=next(i for i,n in enumerate(g.node) if n.output==['halo_u8']);nodes=list(g.node)
nodes[i:j+1]=[
 helper.make_node('QLinearConv',['ch9_u8','q349_scale','q349_x_zero_u8','ep3_w','q349_scale','q349_w_zero_i8','q349_scale','q349_x_zero_u8'],['ep3'],kernel_shape=[1,3],pads=[0,1,0,1]),
 helper.make_node('QLinearConv',['ep3','q349_scale','q349_x_zero_u8','ep3_code_w','q349_scale','q349_w_zero_i8','q349_scale','q349_x_zero_u8','ep3_code_b'],['ep3_codes'],kernel_shape=[1,10],pads=[0,0,0,9]),
 helper.make_node('QLinearConv',['ep3_codes','q349_scale','q349_x_zero_u8','ep3_halo_w','q349_scale','q349_w_zero_i8','q349_scale','q349_x_zero_u8','ep3_halo_b'],['halo_u8'],kernel_shape=[11,20],pads=[5,14,5,5])]
del g.node[:];g.node.extend(nodes);del g.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
