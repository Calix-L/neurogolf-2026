#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task165_direct_conv.onnx"
m = onnx.load(ROOT / "tmp_v91/task165.onnx")
tmpl = onnx.numpy_helper.to_array(
    next(x for x in m.graph.initializer if x.name == "tmpl")
).astype(np.float32)
w = np.zeros((1, 10, 4, 7), np.float32)
w[:, 0] = -tmpl
m.graph.initializer.append(numpy_helper.from_array(w, "direct_w"))
nodes = [helper.make_node("Conv", ["input", "direct_w"], ["kcount"],
                          pads=[0, -2, -10, -12])]
nodes.extend(list(m.graph.node[4:]))
del m.graph.node[:]
m.graph.node.extend(nodes)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
