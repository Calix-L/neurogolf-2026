#!/usr/bin/env python3
from pathlib import Path
import onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
m0=onnx.load(ROOT/'tmp_v91/task187.onnx')
for stop,name in [(36,'h1'),(57,'v1'),(61,'h1b1'),(64,'h1b2'),(67,'h1b4')]:
 m=onnx.load(ROOT/'tmp_v91/task187.onnx')
 src=m.graph.node[stop].output[0]
 nodes=list(m.graph.node[:stop+1]);nodes.append(helper.make_node('BitwiseXor',['safe_name_37',src],['safe_name_101']));nodes.extend(list(m.graph.node[72:]));del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
 used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used];del m.graph.initializer[:];m.graph.initializer.extend(keep)
 p=OUT/f'task187_trunc_{name}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
