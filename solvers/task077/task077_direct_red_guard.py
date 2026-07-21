#!/usr/bin/env python3
"""Use the binary red mask directly as the original-pixel guard."""
from pathlib import Path
import onnx
ROOT=Path(__file__).resolve().parents[1];HERE=Path(__file__).resolve().parent
m=onnx.load(ROOT/'tmp_v91/task077.onnx');g=m.graph;del g.value_info[:]
t=next(n for n in g.node if n.output and n.output[0]=='T');g.node.remove(t)
fill=next(n for n in g.node if n.output and n.output[0]=='fill');fill.input[1]='R'
used={x for n in g.node for x in n.input}
for x in list(g.initializer):
 if x.name not in used:g.initializer.remove(x)
onnx.checker.check_model(m,full_check=True)
p=HERE/'task077_direct_red_guard.onnx';onnx.save(m,p);print(p)
