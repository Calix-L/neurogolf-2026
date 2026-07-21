#!/usr/bin/env python3
"""Probe variadic numeric vertical unions and sparse packing for task077."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v254_exact_rolling/task077.onnx"

for op in ("Max", "Sum"):
    model = onnx.load(SOURCE)
    g = model.graph
    remove = {"vor0_7", "vor1_8", "vor2_9", "vor3_10"}
    pos = min(i for i, n in enumerate(g.node) if any(x in remove for x in n.output))
    kept = [n for n in g.node if not any(x in remove for x in n.output)]
    kept.insert(pos, helper.make_node(op, ["red_1", "v0_3", "v1_4", "v3_5", "v4_6"],
                                      ["vor3_10"], name="vertical_" + op.lower()))
    del g.node[:]
    g.node.extend(kept)

    del g.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    out = HERE / f"task077_vertical_{op.lower()}_sparse.onnx"
    onnx.save(model, out)
    print(out)
