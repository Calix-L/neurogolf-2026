#!/usr/bin/env python3
from pathlib import Path
import onnx
ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent
stages={30:'h2a',33:'h4a',36:'h8a',39:'vd1',42:'vd2',45:'vd4',48:'vd8',51:'vu2',54:'vu4',57:'vu8',64:'h1b',67:'h2b',70:'h4b'}
for ni,tag in stages.items():
 m=onnx.load(ROOT/'tmp_v91/task187.onnx');n=m.graph.node[ni];old=n.output[0];new=n.input[0]
 # Remove the whole shift/and/or triple ending at ni (vertical and horizontal).
 drop={ni,ni-1,ni-2}
 nodes=[]
 for j,x in enumerate(m.graph.node):
  if j in drop:continue
  for k,v in enumerate(x.input):
   if v==old:x.input[k]=new
  nodes.append(x)
 del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
 used={x for q in m.graph.node for x in q.input};keep=[x for x in m.graph.initializer if x.name in used];del m.graph.initializer[:];m.graph.initializer.extend(keep)
 p=OUT/f'task187_no_{tag}.onnx';onnx.checker.check_model(m,full_check=True);onnx.save(m,p)
