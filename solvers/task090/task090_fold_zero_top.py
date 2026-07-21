#!/usr/bin/env python3
"""Fold task090's first three always-zero top-selector outputs."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v179_pool" / "task090.onnx"
OUTPUT = Path(__file__).resolve().parent / "task090_fold_zero_top.onnx"
DELETED = {"bTop1", "bTop2", "bTop3"}

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    if node.output and node.output[0] in DELETED:
        continue
    node.input[:] = ["c0" if name in DELETED else name for name in node.input]
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)
kept_vi = [item for item in model.graph.value_info if item.name not in DELETED]
del model.graph.value_info[:]
model.graph.value_info.extend(kept_vi)

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
