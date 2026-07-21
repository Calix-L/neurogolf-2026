"""Repair missed sparse vertical cuts using repeated singleton residual rows."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'external/neurogolf7300/submission7300+'/'task105.onnx'
OUT=Path(__file__).with_name('task105_singleton_fallback.onnx')
m=onnx.load(SRC); nodes=list(m.graph.node)
insert=next(i for i,n in enumerate(nodes) if n.output and n.output[0]=='row_last_idx')+1
extra=[
 helper.make_node('Equal',['h_extra_count','one'],['singleton_rows']),
 helper.make_node('Cast',['singleton_rows'],['singleton_f'],to=TensorProto.FLOAT16),
 helper.make_node('ReduceSum',['singleton_f','fb_axis3'],['singleton_count'],keepdims=1),
 helper.make_node('Greater',['singleton_count','fb_one_h'],['fallback_needed']),
 helper.make_node('ReduceSum',['one_crop','fb_axis2'],['visible_col_count'],keepdims=1),
 helper.make_node('Not',['col_last_b'],['not_last_col']),
 helper.make_node('Greater',['col_pos','fb_zero_i64'],['after_left_col']),
 helper.make_node('And',['not_last_col','after_left_col'],['interior_col']),
 helper.make_node('Where',['interior_col','visible_col_count','zero'],['interior_col_score']),
 helper.make_node('ArgMax',['interior_col_score'],['fallback_col_i'],axis=3,keepdims=1),
 helper.make_node('Equal',['col_pos','fallback_col_i'],['fallback_col_b']),
 helper.make_node('And',['fallback_col_b','fallback_needed'],['fallback_seed_b']),
 helper.make_node('Or',['v_seed_b','fallback_seed_b'],['v_seed2_b']),
 helper.make_node('Where',['v_seed2_b','zero','one'],['not_v_seed2']),
 helper.make_node('Einsum',['one_crop','not_v_seed2'],['h_extra_count2'],equation='bchw,nxyw->nxyh'),
]
nodes[insert:insert]=extra
for n in nodes[insert+len(extra):]:
 if n.output and n.output[0] in {'h_extra_b','row_score'}:
  n.input[0 if n.output[0]=='h_extra_b' else 1]='h_extra_count2'
 if n.output and n.output[0]=='col_inside_score':n.input[0]='v_seed2_b'
del m.graph.node[:];m.graph.node.extend(nodes)
m.graph.initializer.extend([
 numpy_helper.from_array(np.array([3],np.int64),'fb_axis3'),
 numpy_helper.from_array(np.array([2],np.int64),'fb_axis2'),
 numpy_helper.from_array(np.array(1,np.float16),'fb_one_h'),
 numpy_helper.from_array(np.array(0,np.int64),'fb_zero_i64')])
del m.graph.value_info[:];onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
