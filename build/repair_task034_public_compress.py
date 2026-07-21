#!/usr/bin/env python3
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parent
src = ROOT / "datasets/afr1ste_neurogolf-6323-15-controlled-public-artifact/task034.onnx"
out = ROOT / "solvers_agent_task034_sparse/task034_public_repaired.onnx"
m = onnx.load(src)
gate_outputs = {n.output[0] for n in m.graph.node[:4]}
nodes = list(m.graph.node[4:])
for n in nodes:
    n.input[:] = ["input" if x == "input_compress_batch_gate" else x for x in n.input]
del m.graph.node[:]
m.graph.node.extend(nodes)
used = {x for n in nodes for x in n.input}
kept = [x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(kept)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, out)
print(out)
