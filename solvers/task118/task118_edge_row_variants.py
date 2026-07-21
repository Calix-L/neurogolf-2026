#!/usr/bin/env python3
"""Probe one-row center-domain reductions for task118."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent

for mode in ("drop_top", "drop_bottom"):
    model = onnx.load(ROOT / "solvers_agent_task118_fast" / "task118_compact_baseline_repair.onnx")
    for node in model.graph.node:
        if node.output and node.output[0] == "ch2":
            next(a for a in node.attribute if a.name == "pads").ints[:] = [0, 0, -5, -2]
        elif node.output and node.output[0] in {"s2", "s3"}:
            # 20x24 maps. Keep the compact horizontal origin (centers 1..24).
            next(a for a in node.attribute if a.name == "pads").ints[:] = (
                [0, 2, 1, 0] if mode == "drop_top" else [1, 2, 0, 0])
        elif node.output and node.output[0] == "expanded":
            # Restore a full 25x28 aligned render.
            next(a for a in node.attribute if a.name == "pads").ints[:] = (
                [6, 4, 5, 6] if mode == "drop_top" else [5, 4, 6, 6])
    pads_hw = next(item for item in model.graph.initializer if item.name == "pads_hw")
    index = list(model.graph.initializer).index(pads_hw)
    model.graph.initializer.remove(pads_hw)
    model.graph.initializer.insert(index, numpy_helper.from_array(
        np.array([0, 0, 5, 2], dtype=np.int64), "pads_hw"))
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    target = HERE / f"task118_{mode}_full_render.onnx"
    onnx.save(model, target)
    print(target)
