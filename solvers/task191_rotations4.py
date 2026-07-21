#!/usr/bin/env python3
"""Keep four generator rotations, omit two reflection-only match channels."""
from pathlib import Path
import onnx
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v92/task191.onnx');g=m.graph;del g.value_info[:]
vk=next(n for n in g.node if n.output and n.output[0]=='validity_kernel');del vk.input[4:]
ek=next(n for n in g.node if n.output and n.output[0]=='excl_kernel_tf_i8');del ek.input[4:]
# Remove nodes/initializers no longer on a path to output.
needed={'output'};keep=[]
for n in reversed(g.node):
 if any(o in needed for o in n.output):
  keep.append(n);needed.update(n.input)
del g.node[:];g.node.extend(reversed(keep))
for x in list(g.initializer):
 if x.name not in needed:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task191_rotations4.onnx';onnx.save(m,p);print(p)
