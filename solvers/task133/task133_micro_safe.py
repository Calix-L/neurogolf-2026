#!/usr/bin/env python3
from pathlib import Path
import onnx

ROOT=Path(__file__).resolve().parents[1];OUT=Path(__file__).resolve().parent/'task133_micro_safe.onnx'
m=onnx.load(ROOT/'tmp_v98/task133.onnx')
redirect={'Wd':'Wm1','vx':'vx1'};drop=set(redirect);nodes=[]
for n in m.graph.node:
 if any(o in drop for o in n.output):continue
 for i,x in enumerate(n.input):
  if x in redirect:n.input[i]=redirect[x]
 nodes.append(n)
del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True);onnx.save(m,OUT);print(OUT)
