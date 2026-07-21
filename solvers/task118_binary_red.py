#!/usr/bin/env python3
"""Binary red scoring plus saturated union render and direct target mask."""
from pathlib import Path
import numpy as np,onnx
from onnx import helper,numpy_helper
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v91/task118.onnx');g=m.graph;del g.value_info[:]
W=next(x for x in g.initializer if x.name=='W1');idx=list(g.initializer).index(W)
w=np.zeros((1,10,1,1),np.float32);w[0,2,0,0]=1
del g.initializer[idx];g.initializer.insert(idx,numpy_helper.from_array(w,'W1'))
for name in ('s2','s3'):
 n=next(n for n in g.node if n.output and n.output[0]==name);n.input[2]='zu'
pcount=next(n for n in g.node if n.output and n.output[0]=='pcount')
g.initializer.append(numpy_helper.from_array(np.array(1/255,np.float32),'sat_scale'))
pcount.input[6]='sat_scale'
for name in ('fiv','gtp','S'):
 g.node.remove(next(n for n in g.node if name in n.output))
pad=next(n for n in g.node if n.output and n.output[0]=='Spad');at=list(g.node).index(pad)
g.node.insert(at,helper.make_node('Less',['vc','pcount'],['S'],name='covered_nonred'))
used={x for n in g.node for x in n.input}
for x in list(g.initializer):
 if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task118_binary_red.onnx';onnx.save(m,p);print(p)
