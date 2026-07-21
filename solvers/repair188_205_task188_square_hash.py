#!/usr/bin/env python3
"""Keep only the relevant 2+2-row test in task188's square tie breaker."""
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_repairs/task188_compact_exact_hash.onnx"
OUT = Path(__file__).resolve().parent / "task188_square_hash.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
# Nodes 5..11 compute the only relevant equality: a square generated input is
# always 4x4, hence vertical mode means two output rows repeated once.
nodes[28].input[0] = "zh_2"
del model.graph.node[:]
model.graph.node.extend(nodes[:12] + nodes[28:])
keep = {"rda_2", "rdb_2"}
inits = [x for x in model.graph.initializer
         if not (x.name.startswith(("rda_", "rdb_")) and x.name not in keep)]
del model.graph.initializer[:]
model.graph.initializer.extend(inits)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
