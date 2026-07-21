"""Compress the strict task105 hash solver below cost 1750."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v110/task105.onnx'
OUT=Path(__file__).with_name('task105_exact_hash_compact.onnx')
m=onnx.load(SRC); nodes=list(m.graph.node)

# Replace six row-line boolean planes with one dynamic ScatterElements mask.
drop={'row_top_b','row_bot_b','row_border_b','row_cut0_b','row_cut_b','row_line_b'}
first=min(i for i,n in enumerate(nodes) if n.output and n.output[0] in drop)
nodes=[n for n in nodes if not (n.output and n.output[0] in drop)]
insert=[
 # Put unconditional borders after the optional cut so duplicate indices are
 # overwritten by True rather than by a false horizontal flag.
 helper.make_node('Concat',['content_first','top_i','bot_i'],['row_line_indices'],axis=3),
 helper.make_node('Concat',['horizontal','true_1111','true_1111'],['row_line_updates'],axis=3),
 helper.make_node('ScatterElements',['row_line_base','row_line_indices','row_line_updates'],['row_line_b'],axis=3),
]
nodes[first:first]=insert

# Build small row/column scores in f16, then cast the 21-value concatenation.
for n in nodes:
 if n.output and n.output[0]=='row_inside_score': n.input[1:]=['one_h','zero_h']
 if n.output and n.output[0]=='row_score': n.input[2]='neg10_h'
 if n.output and n.output[0]=='col_inside_score': n.input[1:]=['one_h','neg05_h']
 if n.output and n.output[0]=='col_score': n.input[2]='neg10_h'
 if n.output and n.output[0]=='term_updates': n.output[0]='term_updates_h'
scatter=next(i for i,n in enumerate(nodes) if n.output and n.output[0]=='terms')
nodes.insert(scatter,helper.make_node('Cast',['term_updates_h'],['term_updates'],to=TensorProto.FLOAT))

del m.graph.node[:];m.graph.node.extend(nodes)
m.graph.initializer.extend([
 numpy_helper.from_array(np.zeros((1,1,1,12),np.bool_),'row_line_base'),
 numpy_helper.from_array(np.ones((1,1,1,1),np.bool_),'true_1111'),
 numpy_helper.from_array(np.array(1,np.float16),'one_h'),
 numpy_helper.from_array(np.array(0,np.float16),'zero_h'),
 numpy_helper.from_array(np.array(-10,np.float16),'neg10_h'),
 numpy_helper.from_array(np.array(-.5,np.float16),'neg05_h'),
])
used={x for n in nodes for x in n.input}
kept=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(kept)
del m.graph.value_info[:];onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
