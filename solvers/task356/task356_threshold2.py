#!/usr/bin/env python3
"""Probe whether generator geometry makes four directional masks 2-of-4."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
m = onnx.load(ROOT / "tmp_v254_exact_rolling/task356.onnx")
g = m.graph
remove = {"row_u", "col_u", "score_u"}
pos = min(i for i,n in enumerate(g.node) if any(x in remove for x in n.output))
kept = [n for n in g.node if not any(x in remove for x in n.output)]
kept.insert(pos, helper.make_node("Sum", ["left_u","right_u","top_u","bottom_u"],
                                  ["score_u"], name="threshold_sum"))
del g.node[:];g.node.extend(kept)
for x in g.initializer:
    if x.name == "xzp": x.CopyFrom(numpy_helper.from_array(np.asarray(3,np.uint8),"xzp"))
del g.value_info[:]
m=onnx.shape_inference.infer_shapes(m,strict_mode=True)
onnx.checker.check_model(m,full_check=True)
out=HERE/'task356_threshold2.onnx';onnx.save(m,out);print(out)
