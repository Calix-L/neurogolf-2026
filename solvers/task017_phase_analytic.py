#!/usr/bin/env python3
"""Analytic task017: infer L, recover border phases, infer M, synthesize grid."""

from pathlib import Path
import json
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
OUT=HERE/'task017_phase_analytic.onnx'
base=onnx.load(ROOT/'tmp_v98/task017.onnx')
old={x.name:numpy_helper.to_array(x) for x in base.graph.initializer}
linear=np.load(HERE/'hist_linear_weights.npz')
left=[];right=[]
for d in range(4,10):
    li=[];ri=[]
    for start in (0,21):li.extend(start+np.arange(12));ri.extend(start+np.arange(d,d+12))
    left.append(li);right.append(ri)

def I(a,n):return numpy_helper.from_array(np.asarray(a),n)
inits=[
 I(np.asarray([0,0],np.int64),'top_starts'),I(np.asarray([1,21],np.int64),'top_ends'),
 I(np.asarray([0,0],np.int64),'left_starts'),I(np.asarray([21,1],np.int64),'left_ends'),
 I(np.asarray([2,3],np.int64),'spatial_axes'),
 I(np.asarray(left,np.int64),'pair_left'),I(np.asarray(right,np.int64),'pair_right'),
 I(np.asarray([-1],np.int64),'last_axis'),
 I(np.asarray([0,1],np.int64),'axes_01'),I(np.asarray(4,np.int8),'four_i8'),
 I(np.arange(21,dtype=np.int8),'positions'),I(np.asarray([21],np.int64),'phase_flat_shape'),
 I(np.zeros(9,np.uint8),'phase_seed'),I(np.asarray(0,np.int64),'idx0_scalar'),
 I(np.arange(4,10,dtype=np.int8),'mod_values'),I(linear['qweights'].astype(np.int8),'hist_weights'),
 I(linear['qbias'].astype(np.int32),'hist_bias'),I(np.asarray([1],np.int64),'color_start'),
 I(np.asarray([10],np.int64),'color_end'),I(np.asarray([1],np.int64),'color_axis'),I(np.asarray([0],np.int64),'axis0'),
 I(np.asarray(1,np.int8),'one_i8'),I(np.asarray(2,np.int8),'two_i8'),
 I(np.asarray(0,np.uint8),'zero_u8'),
 I(np.arange(10,dtype=np.float32),'channel_ids_f'),
 I(np.asarray([1,1,21,1],np.int64),'row_shape'),I(np.asarray([1,1,1,21],np.int64),'col_shape'),
 I(old['pad18_pads_26_13'],'pads'),I(old['pad18_axes_26_14'],'pad_axes'),
 I(old['padval_i8'],'padval'),I(old['channel_values_i8'],'channel_values'),
]
N=helper.make_node
nodes=[
 N('Slice',['input','top_starts','top_ends','spatial_axes'],['top_planes']),
 N('Einsum',['top_planes','channel_ids_f'],['top_f'],equation='bchw,c->bhw'),N('Cast',['top_f'],['top_flat'],to=TensorProto.UINT8),
 N('Slice',['input','left_starts','left_ends','spatial_axes'],['left_planes']),
 N('Einsum',['left_planes','channel_ids_f'],['left_f'],equation='bchw,c->bwh'),N('Cast',['left_f'],['left_flat'],to=TensorProto.UINT8),
 N('Concat',['top_flat','left_flat'],['border_labels'],axis=2),
 N('Gather',['border_labels','pair_left'],['pair_a'],axis=2),N('Gather',['border_labels','pair_right'],['pair_b'],axis=2),
 N('Equal',['pair_a','pair_b'],['pair_eq']),N('Mul',['pair_a','pair_b'],['pair_product']),
 N('Where',['pair_eq','zero_u8','pair_product'],['mismatch_values']),
 N('ReduceMax',['mismatch_values','last_axis'],['period_mismatch'],keepdims=0),
 N('ArgMin',['period_mismatch'],['length_id_2d'],axis=2,keepdims=0),
 N('Squeeze',['length_id_2d','axes_01'],['length_id']),N('Cast',['length_id'],['length_id_i8'],to=TensorProto.INT8),
 N('Add',['length_id_i8','four_i8'],['length_i8']),
 # Merge transpose-symmetric borders, then aggregate every same-period phase.
 N('Max',['top_flat','left_flat'],['phase_observed']),N('Mod',['positions','length_i8'],['phases'],fmod=1),
 N('Cast',['phases'],['phases_i64'],to=TensorProto.INT64),N('Reshape',['phase_observed','phase_flat_shape'],['phase_updates']),
 N('ScatterElements',['phase_seed','phases_i64','phase_updates'],['phase_palette'],axis=0,reduction='max'),
 N('Gather',['phase_palette','phases_i64'],['filled_border'],axis=0),
 # Global colour histogram robustly identifies M once L is known.
 N('ReduceSum',['input','spatial_axes'],['all_counts'],keepdims=0),
 N('Slice',['all_counts','color_start','color_end','color_axis'],['color_counts']),
 N('Cast',['color_counts'],['color_counts_u8'],to=TensorProto.UINT8),
 N('Gather',['hist_weights','length_id'],['selected_hist_w'],axis=0),
 N('Gather',['hist_bias','length_id'],['selected_hist_b'],axis=0),
 N('MatMulInteger',['color_counts_u8','selected_hist_w'],['hist_logits0']),N('Add',['hist_logits0','selected_hist_b'],['hist_logits']),
 N('ArgMax',['hist_logits'],['mod_id'],axis=1,keepdims=0),N('Squeeze',['mod_id','axis0'],['mod_id_scalar']),
 N('Gather',['mod_values','mod_id_scalar'],['selected_mod'],axis=0),
 N('Cast',['filled_border'],['filled_i8'],to=TensorProto.INT8),N('Gather',['filled_i8','idx0_scalar'],['b0'],axis=0),
 # Full output from B[r]+B[c]-B[0]-1 modulo M.
 N('Reshape',['filled_i8','row_shape'],['brow']),N('Reshape',['filled_i8','col_shape'],['bcol']),
 N('Mul',['selected_mod','two_i8'],['twomod']),N('Sub',['twomod','b0'],['corr0']),N('Sub',['corr0','one_i8'],['correction']),
 N('Add',['brow','correction'],['brow_corrected']),N('Add',['brow_corrected','bcol'],['grid_positive']),
 N('Mod',['grid_positive','selected_mod'],['pattern0'],fmod=1),
 N('Pad',['pattern0','pads','padval','pad_axes'],['labels30']),N('Equal',['labels30','channel_values'],['output']),
]
graph=helper.make_graph(nodes,'task017_phase_analytic',[base.graph.input[0]],[base.graph.output[0]],inits)
model=helper.make_model(graph,opset_imports=list(base.opset_import),ir_version=base.ir_version)
model=onnx.shape_inference.infer_shapes(model,strict_mode=True);onnx.checker.check_model(model,full_check=True)
onnx.save(model,OUT);print(OUT)
