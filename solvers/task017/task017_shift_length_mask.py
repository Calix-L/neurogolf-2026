#!/usr/bin/env python3
"""Infer period from two borders, then classify only same-period candidates."""

from pathlib import Path
import json
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
HERE=Path(__file__).resolve().parent
OUT=HERE/'task017_shift_length_mask.onnx'

cfg=json.loads((HERE/'length_mask_probes.json').read_text())
coords=[tuple(x) for x in cfg['coords']]
pair_bases=json.loads((HERE/'length_pairs.json').read_text())['bases']
m=onnx.load(ROOT/'tmp_v98/task017.onnx')
a={x.name:numpy_helper.to_array(x) for x in m.graph.initializer}
params=a['candidate_params'];rr,cc=np.indices((21,21));pats=[]
for mod,length,offset in params:
    r=(int(offset)+rr)%int(length)-int(length)//2
    c=(int(offset)+cc)%int(length)-int(length)//2
    pats.append((r*r+c*c)%int(mod)+1)
pats=np.asarray(pats,np.uint8)
samples=np.asarray([[pats[i,r,c] for r,c in coords] for i in range(106)],np.uint8)
k=len(coords)
sample_idx=np.empty((1,10,k,2),np.int64)
for ch in range(10): sample_idx[0,ch]=coords
groups=[np.where(params[:,1]==length)[0] for length in range(4,10)]
width=max(map(len,groups));assert width==25
group_idx=np.stack([np.pad(g.astype(np.int32),(0,width-len(g)),constant_values=int(g[0]))
                    for g in groups])

# Border label order is top row 0..20 followed by left column 0..20.
left=[];right=[]
for d in range(4,10):
    li=[];ri=[]
    for code in pair_bases:
        base=0 if code < 12 else 21
        pos=code if code < 12 else code-12
        li.append(base+pos);ri.append(base+pos+d)
    left.append(li);right.append(ri)

def init(arr,name):m.graph.initializer.append(numpy_helper.from_array(np.asarray(arr),name))

prefix={'sample_planes','input_sample_i64','input_sample_u8','matches_b','matches_u8',
        'scores_i32','best_id_2d','best_id','selected_params_u8'}
suffix=[n for n in m.graph.node if not any(o in prefix for o in n.output)]
nodes=[
 helper.make_node('Slice',['input','top_starts','top_ends','spatial_axes'],['top_planes']),
 helper.make_node('ArgMax',['top_planes'],['top_i64'],axis=1,keepdims=1),
 helper.make_node('Cast',['top_i64'],['top_u8'],to=TensorProto.UINT8),
 helper.make_node('Slice',['input','left_starts','left_ends','spatial_axes'],['left_planes']),
 helper.make_node('ArgMax',['left_planes'],['left_i64'],axis=1,keepdims=1),
 helper.make_node('Cast',['left_i64'],['left_u8'],to=TensorProto.UINT8),
 helper.make_node('Reshape',['top_u8','flat21'],['top_flat']),
 helper.make_node('Reshape',['left_u8','flat21'],['left_flat']),
 helper.make_node('Concat',['top_flat','left_flat'],['border_labels'],axis=2),
 helper.make_node('Gather',['border_labels','pair_left'],['pair_a'],axis=2),
 helper.make_node('Gather',['border_labels','pair_right'],['pair_b'],axis=2),
 helper.make_node('Equal',['pair_a','pair_b'],['pair_eq']),
 helper.make_node('Mul',['pair_a','pair_b'],['pair_product']),
 helper.make_node('Equal',['pair_product','zero_u8'],['pair_invalid']),
 helper.make_node('Or',['pair_eq','pair_invalid'],['no_mismatch_b']),
 helper.make_node('Cast',['no_mismatch_b'],['no_mismatch_u8'],to=TensorProto.UINT8),
 helper.make_node('QLinearMatMul',['no_mismatch_u8','unit_scale','zero_u8','ones_pairs',
                                  'unit_scale','zero_u8','unit_scale','zero_u8'],['period_scores']),
 helper.make_node('Squeeze',['period_scores','last_axis'],['period_scores_3d']),
 helper.make_node('ArgMax',['period_scores_3d'],['length_id_2d'],axis=2,keepdims=0),
 helper.make_node('Squeeze',['length_id_2d','axes_01'],['length_id']),
 helper.make_node('Gather',['length_group_indices','length_id'],['candidate_ids'],axis=0),
 helper.make_node('Gather',['candidate_samples','candidate_ids'],['selected_samples'],axis=0),
 helper.make_node('GatherND',['input','class_sample_idx'],['class_planes'],batch_dims=2),
 helper.make_node('ArgMax',['class_planes'],['class_i64'],axis=1,keepdims=1),
 helper.make_node('Cast',['class_i64'],['class_u8'],to=TensorProto.UINT8),
 helper.make_node('Equal',['selected_samples','class_u8'],['matches_b']),
 helper.make_node('Cast',['matches_b'],['matches_u8'],to=TensorProto.UINT8),
 helper.make_node('QLinearMatMul',['matches_u8','unit_scale','zero_u8','onesk','unit_scale',
                                  'zero_u8','unit_scale','zero_u8'],['scores_u8']),
 helper.make_node('ArgMax',['scores_u8'],['local_id_2d'],axis=1,keepdims=0),
 helper.make_node('Squeeze',['local_id_2d','idx_len'],['local_id']),
 helper.make_node('Gather',['candidate_ids','local_id'],['best_id_i32'],axis=0),
 helper.make_node('Cast',['best_id_i32'],['best_id'],to=TensorProto.INT64),
 helper.make_node('Gather',['candidate_params','best_id'],['selected_params_u8'],axis=0),
]
del m.graph.node[:];m.graph.node.extend(nodes+suffix)
replace={'candidate_samples','sample_nd_idx','ones9'}
kept=[x for x in m.graph.initializer if x.name not in replace]
del m.graph.initializer[:];m.graph.initializer.extend(kept)
init(samples,'candidate_samples');init(sample_idx,'class_sample_idx');init(np.ones((k,1),np.uint8),'onesk')
init(group_idx,'length_group_indices');init(np.asarray([0,0],np.int64),'top_starts')
init(np.asarray([1,21],np.int64),'top_ends');init(np.asarray([0,0],np.int64),'left_starts')
init(np.asarray([21,1],np.int64),'left_ends');init(np.asarray([2,3],np.int64),'spatial_axes')
init(np.asarray([1,1,21],np.int64),'flat21');init(np.asarray(left,np.int64),'pair_left')
init(np.asarray(right,np.int64),'pair_right');init(np.asarray([-1],np.int64),'last_axis')
init(np.ones((len(pair_bases),1),np.uint8),'ones_pairs')
init(np.asarray([0,1],np.int64),'axes_01')
del m.graph.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True);onnx.checker.check_model(m,full_check=True)
onnx.save(m,OUT);print(OUT)
