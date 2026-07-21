#!/usr/bin/env python3
"""Try the minimum source-visible connectivity propagation depth."""

from pathlib import Path
import sys
import onnx

HERE = Path(__file__).resolve().parent
depth = int(sys.argv[1])
assert depth in (1, 2)
m = onnx.load(HERE / "task076_remap.onnx")
g = m.graph
cast = next(n for n in g.node if n.output and n.output[0] == "source_component")
cast.input[0] = f"source_step{depth}_mask"
for d in range(depth + 1, 4):
    for out in (f"source_step{d-1}_pool", f"source_step{d}_mask"):
        node = next((n for n in g.node if out in n.output), None)
        if node is not None:
            g.node.remove(node)
onnx.checker.check_model(m, full_check=True)
target = HERE / f"task076_propagate{depth}.onnx"
onnx.save(m, target)
print(target)
