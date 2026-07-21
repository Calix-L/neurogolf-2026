#!/usr/bin/env python3
from pathlib import Path
import onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
steps=[('safe_name_7','safe_name_37','d1'),('safe_name_8','safe_name_46','d2'),('safe_name_9','safe_name_48','d4'),('safe_name_10','safe_name_50','d8'),('safe_name_11','safe_name_51','u1'),('safe_name_13','safe_name_52','u4'),('safe_name_15','safe_name_53','u8')]
for count in range(1,len(steps)+1):
 m=onnx.load(OUT/'task187_unpack_u8.onnx');nodes=[]
 # Insert immediately before XOR(open, flood) at the node producing safe_name_101.
 target=next(i for i,n in enumerate(m.graph.node) if 'safe_name_101' in n.output);nodes.extend(list(m.graph.node[:target]));cur='safe_name_100'
 for i,(idx,mask,tag) in enumerate(steps[:count]):
  g=f'ex_g{i}';a=f'ex_a{i}';o=f'ex_o{i}';nodes.append(helper.make_node('Gather',[cur,idx],[g],axis=2));nodes.append(helper.make_node('BitwiseAnd',[mask,g],[a]));nodes.append(helper.make_node('BitwiseOr',[cur,a],[o]));cur=o
 nodes.append(helper.make_node('BitwiseXor',['safe_name_37',cur],['safe_name_101']));nodes.extend(list(m.graph.node[target+1:]));del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
 p=OUT/f'task187_extra{count}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p)
