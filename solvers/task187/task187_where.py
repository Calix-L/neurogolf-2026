#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task187_where_fill.onnx'
m=onnx.load(ROOT/'tmp_v91/task187.onnx');m.graph.initializer.append(numpy_helper.from_array(np.array(2,np.uint8),'fill2'))
nodes=list(m.graph.node[:86])       # through boolean interior mask safe_name_116
nodes.extend(list(m.graph.node[87:89])) # scalar color Conv + Cast
nodes.append(helper.make_node('Where',['safe_name_116','fill2','safe_name_119'],['safe_name_120']))
nodes.extend(list(m.graph.node[90:]));del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used];del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
