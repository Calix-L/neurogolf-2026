#!/usr/bin/env python3
"""Generator-aware branch ablations for task133."""
from pathlib import Path
import onnx

ROOT=Path(__file__).resolve().parents[1]
SRC=ROOT/'tmp_v98/task133.onnx'; OUT=Path(__file__).resolve().parent

for branch in range(1,5):
 m=onnx.load(SRC); seed=f'seed{branch}'; stamp=f'stamp{branch}'
 nodes=[n for n in m.graph.node if n.output not in ([seed],[stamp])]
 mx=next(n for n in nodes if n.output==['outgrid']);mx.input[:]=[x for x in mx.input if x!=stamp]
 del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
 used={x for n in m.graph.node for x in n.input}; keep=[x for x in m.graph.initializer if x.name in used]
 del m.graph.initializer[:];m.graph.initializer.extend(keep)
 p=OUT/f'task133_drop_branch{branch}.onnx'
 onnx.checker.check_model(m,full_check=True);onnx.save(m,p);print(p)
