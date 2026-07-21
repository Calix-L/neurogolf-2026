#!/usr/bin/env python3
"""Four-direction enclosure test on the existing 25x25 bitboard."""
from pathlib import Path
import numpy as np, onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).resolve().parent/'task187_fourdir.onnx'
m=onnx.load(ROOT/'tmp_v91/task187.onnx')
nodes=list(m.graph.node[:8])  # packing through walls=safe_name_36, open=~walls=safe_name_37
m.graph.initializer.extend([
 numpy_helper.from_array(np.array(16,np.uint32),'sh16'),
 numpy_helper.from_array(np.minimum(np.arange(25)+16,24).astype(np.int64),'next16'),
 numpy_helper.from_array(np.maximum(np.arange(25)-8,0).astype(np.int64),'prev8'),
 numpy_helper.from_array(np.maximum(np.arange(25)-16,0).astype(np.int64),'prev16'),
])

def shift_chain(src,prefix,direction):
 cur=src
 for i,(sh,nm) in enumerate([('safe_name_2','1'),('safe_name_3','2'),('safe_name_4','4'),('safe_name_5','8'),('sh16','16')]):
  q=f'{prefix}s{nm}'; out=f'{prefix}{nm}'
  nodes.append(helper.make_node('BitShift',[cur,sh],[q],direction=direction))
  nodes.append(helper.make_node('BitwiseOr',[cur,q],[out]));cur=out
 return cur

left=shift_chain('safe_name_36','lp','LEFT')
right=shift_chain('safe_name_36','rp','RIGHT')
nodes.append(helper.make_node('BitShift',[left,'safe_name_2'],['left_strict'],direction='LEFT'))
nodes.append(helper.make_node('BitShift',[right,'safe_name_2'],['right_strict'],direction='RIGHT'))

def vert_chain(src,prefix,indices):
 cur=src
 for j,idx in enumerate(indices):
  q=f'{prefix}g{j}';out=f'{prefix}{j}'
  nodes.append(helper.make_node('Gather',[cur,idx],[q],axis=2))
  nodes.append(helper.make_node('BitwiseOr',[cur,q],[out]));cur=out
 return cur

down=vert_chain('safe_name_36','dn',['safe_name_7','safe_name_8','safe_name_9','safe_name_10','next16'])
up=vert_chain('safe_name_36','up',['safe_name_11','safe_name_12','safe_name_13','prev8','prev16'])
nodes.append(helper.make_node('Gather',[down,'safe_name_7'],['down_strict'],axis=2))
nodes.append(helper.make_node('Gather',[up,'safe_name_11'],['up_strict'],axis=2))
cur='safe_name_37'
for i,x in enumerate(['left_strict','right_strict','down_strict','up_strict']):
 out='safe_name_101' if i==3 else f'enc{i}'
 nodes.append(helper.make_node('BitwiseAnd',[cur,x],[out]));cur=out

nodes.extend(list(m.graph.node[72:]))
del m.graph.node[:];m.graph.node.extend(nodes)
del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input}
keep=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
