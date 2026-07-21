#!/usr/bin/env python3
"""Single-convolution endpoint broadcast experiments for task196."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT=Path(__file__).resolve().parents[1]
OUT=Path(__file__).resolve().parent

for k in (5,7,9,11):
 for mode in ('cross','ring','plusdiag'):
  m=onnx.load(ROOT/'tmp_v91/task196.onnx')
  w=np.zeros((1,1,k,k),np.int8)
  h=k//2
  if mode=='cross': w[0,0,h,:]=1;w[0,0,:,h]=1
  elif mode=='ring': w[0,0,0,:]=w[0,0,-1,:]=1;w[0,0,:,0]=w[0,0,:,-1]=1
  else:
   w[0,0,h,:]=1;w[0,0,:,h]=1
   for i in range(k):w[0,0,i,i]=w[0,0,i,k-1-i]=1
  wi=numpy_helper.from_array(w,f'w_{mode}{k}')
  m.graph.initializer.append(wi)
  nodes=list(m.graph.node[:3])
  nodes.append(helper.make_node('QLinearConv',['bad','qs','zu8',wi.name,'qs','wz','qs','zu8'],['spread'],pads=[h]*4))
  nodes.append(helper.make_node('Less',['spread','blue'],['green']))
  nodes.extend(list(m.graph.node[13:]))
  del m.graph.node[:];m.graph.node.extend(nodes)
  p=OUT/f'task196_{mode}{k}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
