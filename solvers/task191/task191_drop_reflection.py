#!/usr/bin/env python3
"""Drop one reflection channel to identify which accidental matches matter."""
from pathlib import Path
import sys,onnx
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
drop=int(sys.argv[1]);assert drop in (4,5)
m=onnx.load(ROOT/'tmp_v92/task191.onnx');g=m.graph;del g.value_info[:]
for out in ('validity_kernel','excl_kernel_tf_i8'):
 n=next(n for n in g.node if n.output and n.output[0]==out);del n.input[drop]
needed={'output'};keep=[]
for n in reversed(g.node):
 if any(o in needed for o in n.output):keep.append(n);needed.update(n.input)
del g.node[:];g.node.extend(reversed(keep))
for x in list(g.initializer):
 if x.name not in needed:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/f'task191_drop_reflection{drop}.onnx';onnx.save(m,p);print(p)
