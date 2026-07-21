"""Add a compact column-count fallback to public task105 vertical seeds."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'external/neurogolf7300/submission7300+'/'task105.onnx'
HERE=Path(__file__).resolve().parent
for threshold in (1.5,2.5,3.5,4.5,5.5):
 m=onnx.load(SRC); nodes=list(m.graph.node)
 idx=next(i for i,n in enumerate(nodes) if n.output and n.output[0]=='v_seed_b')
 # Rename the original seed and OR it with a plain visible-column count.
 nodes[idx].output[0]='v_seed_original'
 extra=[
  helper.make_node('ReduceSum',['one_crop','fallback_axis2'],['visible_col_count'],keepdims=1),
  helper.make_node('Greater',['visible_col_count','fallback_threshold'],['count_seed']),
  helper.make_node('Or',['v_seed_original','count_seed'],['v_seed_b']),
 ]
 nodes[idx+1:idx+1]=extra
 del m.graph.node[:];m.graph.node.extend(nodes)
 m.graph.initializer.extend([
  numpy_helper.from_array(np.array([2],np.int64),'fallback_axis2'),
  numpy_helper.from_array(np.array(threshold,np.float32),'fallback_threshold')])
 del m.graph.value_info[:];onnx.checker.check_model(m,full_check=True)
 onnx.save(m,HERE/f'task105_colcount_{threshold:.1f}.onnx')
