"""Compact task064 solidity swap using channel masks instead of OneHot paths."""
from pathlib import Path
import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "external/neurogolf7300/submission7300+" / "task064.onnx"
OUT = Path(__file__).with_name("task064_row_solid_swap.onnx")
m = onnx.load(SRC)
tail = list(m.graph.node)[8:]
n = [
 helper.make_node('ReduceSum',['input','ax23'],['counts'],keepdims=1),
 helper.make_node('ArgMax',['counts'],['bg_idx'],axis=1,keepdims=1),
 helper.make_node('ScatterElements',['counts','bg_idx','zerof'],['nonbg_counts'],axis=1),
 helper.make_node('ArgMax',['nonbg_counts'],['raw_box_idx'],axis=1,keepdims=1),
 helper.make_node('Greater',['nonbg_counts','zerof'],['nonbg_present']),
 helper.make_node('ScatterElements',['nonbg_present','raw_box_idx','bfalse'],['raw_marker_ch'],axis=1),
 helper.make_node('Xor',['nonbg_present','raw_marker_ch'],['raw_box_ch']),
 helper.make_node('Cast',['raw_box_ch'],['raw_box_oh'],to=TensorProto.FLOAT),
 helper.make_node('Einsum',['input','raw_box_oh'],['box_rows'],equation='bchw,bcij->bh'),
 helper.make_node('Greater',['box_rows','zero_scalar'],['box_rows_b']),
 helper.make_node('Cast',['box_rows_b'],['box_rows_h'],to=TensorProto.FLOAT16),
 helper.make_node('ReduceSum',['box_rows_h','axis1'],['box_nrows'],keepdims=0),
 helper.make_node('ReduceMax',['box_rows'],['box_width_f'],keepdims=0),
 helper.make_node('Cast',['box_width_f'],['box_width'],to=TensorProto.FLOAT16),
 helper.make_node('Mul',['box_nrows','box_width'],['box_area']),
 helper.make_node('Einsum',['nonbg_counts','raw_box_oh'],['raw_box_count'],equation='bcij,bcij->'),
 helper.make_node('Cast',['raw_box_count'],['raw_box_count_h'],to=TensorProto.FLOAT16),
 helper.make_node('Equal',['raw_box_count_h','box_area'],['rows_are_solid']),
 helper.make_node('Greater',['box_width_f','twof'],['wide_enough']),
 helper.make_node('And',['rows_are_solid','wide_enough'],['raw_is_solid']),
 # ORT 1.24 has no BOOL-value Where kernel, so swap compact UINT8 masks.
 helper.make_node('Cast',['raw_box_ch'],['raw_box_u'],to=TensorProto.UINT8),
 helper.make_node('Cast',['raw_marker_ch'],['raw_marker_u'],to=TensorProto.UINT8),
 helper.make_node('Where',['raw_is_solid','raw_box_u','raw_marker_u'],['box_u']),
 helper.make_node('Where',['raw_is_solid','raw_marker_u','raw_box_u'],['marker_u']),
 helper.make_node('Cast',['marker_u'],['marker_ohf'],to=TensorProto.FLOAT),
 helper.make_node('Cast',['box_u'],['box_ch'],to=TensorProto.BOOL),
 helper.make_node('Where',['box_ch','twof','marker_ohf'],['fg_w']),
]
del m.graph.node[:];m.graph.node.extend(n+tail)
used={x for node in m.graph.node for x in node.input}
kept=[x for x in m.graph.initializer if x.name in used]
# Reuse scalar initializers; only these two are new.
import numpy as np
from onnx import numpy_helper
kept.extend([numpy_helper.from_array(np.array([1],np.int64),'axis1'),numpy_helper.from_array(np.array(0,np.float32),'zero_scalar')])
del m.graph.initializer[:];m.graph.initializer.extend(kept)
del m.graph.value_info[:]
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
