#!/usr/bin/env python3
"""Scanline parity enclosure candidates for task187."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent

def build(horizontal_too=False):
 m=onnx.load(ROOT/'tmp_v91/task187.onnx');nodes=list(m.graph.node[:8])
 m.graph.initializer.extend([
  numpy_helper.from_array(np.maximum(np.arange(25)-8,0).astype(np.int64),'pr8'),
  numpy_helper.from_array(np.maximum(np.arange(25)-16,0).astype(np.int64),'pr16'),
  numpy_helper.from_array(np.array(16,np.uint32),'sh16')])
 for d in (1,2,4,8,16):
  z=np.full((1,1,25,1),np.uint32(0xffffffff));z[:,:,0:d,:]=0
  m.graph.initializer.append(numpy_helper.from_array(z,f'vm{d}'))
 # Horizontal-wall pixels: a wall with an adjacent wall in its row.
 nodes += [helper.make_node('BitShift',['safe_name_36','safe_name_2'],['wl'],direction='LEFT'),
           helper.make_node('BitShift',['safe_name_36','safe_name_2'],['wr'],direction='RIGHT'),
           helper.make_node('BitwiseOr',['wl','wr'],['wn']),
           helper.make_node('BitwiseAnd',['safe_name_36','wn'],['hedge'])]
 cur='hedge'
 for i,(idx,d) in enumerate(zip(['safe_name_11','safe_name_12','safe_name_13','pr8','pr16'],[1,2,4,8,16])):
  q=f'pg{i}';qm=f'pgm{i}';o=f'px{i}'
  nodes.append(helper.make_node('Gather',[cur,idx],[q],axis=2))
  nodes.append(helper.make_node('BitwiseAnd',[q,f'vm{d}'],[qm]))
  nodes.append(helper.make_node('BitwiseXor',[cur,qm],[o]));cur=o
 nodes.append(helper.make_node('BitwiseAnd',['safe_name_37',cur],['safe_name_101']))
 nodes.extend(list(m.graph.node[72:]));del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
 used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used];del m.graph.initializer[:];m.graph.initializer.extend(keep)
 p=OUT/'task187_parity_v.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
build()
