"""Locate task105 frame bounds from all visible pixels, not residual seeds."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'external/neurogolf7300/submission7300+'/'task105.onnx'
OUT=Path(__file__).with_name('task105_full_visibility_bounds.onnx')
m=onnx.load(SRC);nodes=list(m.graph.node)
nodes[1:1]=[
 helper.make_node('ReduceMax',['one_crop','vis_axis3'],['row_visible_full'],keepdims=1),
 helper.make_node('ReduceMax',['one_crop','vis_axis2'],['col_visible_full'],keepdims=1),
]
for n in nodes:
 if n.output and n.output[0] in {'row_first_idx','row_last_idx'}:
  n.input[0]='row_visible_full'
  next(a for a in n.attribute if a.name=='axis').i=2
 if n.output and n.output[0]=='col_last_idx':
  n.input[0]='col_visible_full'
del m.graph.node[:];m.graph.node.extend(nodes)
m.graph.initializer.extend([
 numpy_helper.from_array(np.array([3],np.int64),'vis_axis3'),
 numpy_helper.from_array(np.array([2],np.int64),'vis_axis2')])
del m.graph.value_info[:];onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
