#!/usr/bin/env python3
import sys
from pathlib import Path

import onnx
from onnx import helper


root = Path(__file__).resolve().parents[1]
branch = sys.argv[1]
assert branch in {"2", "3"}
m = onnx.load(root / "tmp_v119" / "task089.onnx")
g = m.graph
remove = {f"ctr{branch}", f"cb{branch}", f"v{branch}",
          f"eq{branch}", f"K{branch}"}
old = [n for n in g.node if any(x in remove for x in n.output)]
at = min(list(g.node).index(n) for n in old)
for n in old:
    g.node.remove(n)
g.node.insert(at, helper.make_node("Mod", [f"K{branch}raw", "c15"],
                                   [f"K{branch}"],
                                   name=f"clear_marker_{branch}"))
used = {x for n in g.node for x in n.input if x}
for x in list(g.initializer):
    if x.name not in used:
        g.initializer.remove(x)
del g.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
dst = Path(__file__).resolve().parent / f"task089_mod_branch{branch}.onnx"
onnx.save(m, dst)
print(dst)
