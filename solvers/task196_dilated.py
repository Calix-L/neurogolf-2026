#!/usr/bin/env python3
from pathlib import Path
import onnx
from onnx import helper
ROOT=Path(__file__).resolve().parents[1]; OUT=Path(__file__).resolve().parent
for pos in range(4):
 for dil in ([2,2],[1,2],[2,1]):
  m=onnx.load(ROOT/'tmp_v91/task196.onnx');nodes=list(m.graph.node[:3]);cur='bad'
  for i in range(4):
   p=f'p{i}';kw=dict(kernel_shape=[3,3],pads=[1,1,1,1],strides=[1,1])
   if i==pos:
    kw['dilations']=dil
    kw['pads']=[dil[0],dil[1],dil[0],dil[1]]
   nodes.append(helper.make_node('MaxPool',[cur],[p],**kw))
   if i<3:
    cur=f'b{i}';nodes.append(helper.make_node('Min',[p,'blue'],[cur]))
   else:cur=p
  nodes.append(helper.make_node('Less',[cur,'blue'],['green']));nodes.extend(list(m.graph.node[13:]));del m.graph.node[:];m.graph.node.extend(nodes)
  ds=''.join(map(str,dil));p=OUT/f'task196_d{ds}_at{pos}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p)
