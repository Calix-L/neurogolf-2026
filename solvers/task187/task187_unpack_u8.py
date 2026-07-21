#!/usr/bin/env python3
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task187_unpack_u8.onnx'
m=onnx.load(ROOT/'tmp_v91/task187.onnx')
m.graph.initializer.extend([
 numpy_helper.from_array(np.arange(8,dtype=np.uint8).reshape(1,1,1,8),'bit_shifts_u8'),
 numpy_helper.from_array(np.array(1,np.uint8),'one_bit_u8')])
nodes=list(m.graph.node[:78])
parts=[]
for i,src in enumerate(['safe_name_104','safe_name_105','safe_name_106']):
 sh=f'ub_shift{i}';b=f'ub_bits{i}';nodes.append(helper.make_node('BitShift',[src,'bit_shifts_u8'],[sh],direction='RIGHT'));nodes.append(helper.make_node('BitwiseAnd',[sh,'one_bit_u8'],[b]));parts.append(b)
nodes.append(helper.make_node('BitwiseAnd',['safe_name_107','one_bit_u8'],['ub_last']));parts.append('ub_last')
nodes.append(helper.make_node('Concat',parts,['safe_name_117'],axis=3))
nodes.extend(list(m.graph.node[87:]));del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used];del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
