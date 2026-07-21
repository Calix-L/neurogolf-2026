#!/usr/bin/env python3
"""Build exact-looking tensor-elimination probes for task118."""
from pathlib import Path
import sys,numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
kind=sys.argv[1];assert kind in ('tail','score2','score3','tail_score2','tail_score3')
m=onnx.load(ROOT/'tmp_v91/task118.onnx');g=m.graph;del g.value_info[:]
if 'score' in kind:
 src='s2' if kind.endswith('2') else 's3'
 n=next(n for n in g.node if n.output and n.output[0]=='score');g.node.remove(n)
 for n in g.node:
  for i,x in enumerate(n.input):
   if x=='score':n.input[i]=src
if kind.startswith('tail') or kind=='tail':
 for name in ('fiv','gtp','S'):
  g.node.remove(next(n for n in g.node if name in n.output))
 g.initializer.append(numpy_helper.from_array(np.array(65,np.uint8),'code65'))
 pad=next(n for n in g.node if n.output and n.output[0]=='Spad');at=list(g.node).index(pad)
 g.node.insert(at,helper.make_node('Add',['vc','pcount'],['target_code'],name='target_code'))
 g.node.insert(at+1,helper.make_node('Equal',['target_code','code65'],['S'],name='target_gray'))
used={x for n in g.node for x in n.input}
for x in list(g.initializer):
 if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/f'task118_{kind}.onnx';onnx.save(m,p);print(p)
