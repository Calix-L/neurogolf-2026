#!/usr/bin/env python3
"""Restore task118's valid right-edge center columns without full score maps."""

from pathlib import Path

import onnx

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "solvers_agent_task118_fast" / "task118_compact_baseline_repair.onnx")

# The 23-column compact score maps omit legal generator centers at columns
# 23/24.  Add exactly two right-padding columns (score width 25), while keeping
# the intentionally cropped vertical map that avoids a baseline top-edge false
# positive.  Retune the rendering pad so its output remains 25x27 and aligned.
for node in model.graph.node:
    if node.output and node.output[0] in {"s2", "s3"}:
        pads = next(attr for attr in node.attribute if attr.name == "pads")
        pads.ints[:] = [1, 2, 1, 2]
    if node.output and node.output[0] == "expanded":
        pads = next(attr for attr in node.attribute if attr.name == "pads")
        pads.ints[:] = [5, 4, 5, 4]

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
target = HERE / "task118_right_edge_repair.onnx"
onnx.save(model, target)
print(target)
