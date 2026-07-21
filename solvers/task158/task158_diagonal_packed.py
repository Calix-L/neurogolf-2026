#!/usr/bin/env python3
"""Pack both diagonal tests and replace four shifted color slices."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v92/task158.onnx');g=m.graph
def arr(name):return numpy_helper.to_array(next(x for x in g.initializer if x.name==name))
w_nb=np.concatenate([arr('w_diag_tlbr'),arr('w_diag_trbl')],axis=0)
b_nb=np.concatenate([arr('b_diag_q'),arr('b_diag_q')])
w_diff=np.zeros((2,1,3,3),np.int8)
w_diff[0,0,0,0]=1;w_diff[0,0,2,2]=-1
w_diff[1,0,0,2]=1;w_diff[1,0,2,0]=-1
g.initializer.extend([
 numpy_helper.from_array(w_nb,'w_diag_both'),numpy_helper.from_array(b_nb,'b_diag_both'),
 numpy_helper.from_array(w_diff,'w_diag_diff'),numpy_helper.from_array(np.array([128,128],np.int32),'b_diag_diff'),
 numpy_helper.from_array(np.array(128,np.uint8),'u8_128'),numpy_helper.from_array(np.array([1],np.int64),'axis1_reduce')])
deleted=('tlbr_nb_u8','trbl_nb_u8','tl28','tr28','bl28','br28','tl_eq_br','tlbr_filtered','tr_eq_bl','trbl_filtered','anchor_u8')
for name in deleted:
 g.node.remove(next(n for n in g.node if name in n.output))
for vi in list(g.value_info):
 if vi.name in deleted:g.value_info.remove(vi)
anchor=next(n for n in g.node if n.output and n.output[0]=='row_count_u8');at=list(g.node).index(anchor)
nodes=[
 helper.make_node('QLinearConv',['nonbg_u8','q_xs','zero_u8','w_diag_both','q_xs','q_wzp','q_xs','zero_u8','b_diag_both'],['diag_nb2'],kernel_shape=[3,3],pads=[0,0,-1,-1],name='diag_nonbg_both'),
 helper.make_node('QLinearConv',['color_work','q_xs','zero_u8','w_diag_diff','q_xs','q_wzp','q_xs','zero_u8','b_diag_diff'],['diag_diff2'],kernel_shape=[3,3],pads=[0,0,-1,-1],name='diag_color_diff'),
 helper.make_node('Equal',['diag_diff2','u8_128'],['diag_equal2'],name='diag_equal_both'),
 helper.make_node('Where',['diag_equal2','zero_u8','diag_nb2'],['diag_filtered2'],name='diag_filter_both'),
 helper.make_node('ReduceMax',['diag_filtered2','axis1_reduce'],['anchor_u8'],keepdims=1,name='diag_union')]
for i,n in enumerate(nodes,at):g.node.insert(i,n)
used={x for n in g.node for x in n.input}
for x in list(g.initializer):
 if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task158_diagonal_packed.onnx';onnx.save(m,p);print(p)
