#!/usr/bin/env python3
from pathlib import Path
import numpy as np, onnx
from onnx import helper, numpy_helper, TensorProto
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task165_batchgather.onnx'
m=onnx.load(ROOT/'tmp_v91/task165.onnx')
m.graph.initializer.append(numpy_helper.from_array(np.zeros((1,10,1,1,1),np.int64),'zero10_i64'))
nodes=list(m.graph.node[:27])
nodes += [
 helper.make_node('Reshape',['srow_u8','rs5'],['sr5u']),
 helper.make_node('Cast',['sr5u'],['sr5'],to=TensorProto.INT64),
 helper.make_node('Reshape',['scol','rs5'],['sc5']),
 helper.make_node('Add',['zero10_i64','sr5'],['rows10']),
 helper.make_node('Add',['zero10_i64','sc5'],['cols10']),
 helper.make_node('Concat',['rows10','cols10'],['spatial_idx'],axis=4),
 helper.make_node('GatherND',['input','spatial_idx'],['sparse10'],batch_dims=2),
 m.graph.node[35],
]
del m.graph.node[:];m.graph.node.extend(nodes)
# Drop stale inferred tensors and constants from the replaced tail; the scorer
# charges declared value_info even when disconnected.
del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input}
keep=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
