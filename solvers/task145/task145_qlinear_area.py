#!/usr/bin/env python3
"""Build compact QLinearMul area-ranking variants for task145."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

for scale100 in range(150, 401, 5):
    scale = scale100 / 100.0
    m = onnx.load(ROOT / "tmp_v98/task145.onnx")
    g = m.graph
    nodes = []
    for n in g.node:
        out = n.output[0] if n.output else ""
        if out == "neg_width":
            nodes.append(helper.make_node("Sub", ["twenty_u8", "lr_sum_u8"], ["width_u8"]))
        elif out == "neg_height":
            nodes.append(helper.make_node("Sub", ["twenty_u8", "ud_sum_u8"], ["height_u8"]))
        elif out == "area":
            nodes.append(helper.make_node(
                "QLinearMul",
                ["width_u8", "one_f", "zero_u8", "height_u8", "one_f", "zero_u8",
                 "area_scale", "zero_u8"],
                ["area"],
            ))
        else:
            nodes.append(n)
    del g.node[:]
    g.node.extend(nodes)
    g.initializer.extend([
        numpy_helper.from_array(np.array(1.0, np.float32), "one_f"),
        numpy_helper.from_array(np.array(scale, np.float32), "area_scale"),
    ])
    used = {x for n in g.node for x in n.input}
    keep = [x for x in g.initializer if x.name in used]
    del g.initializer[:]
    g.initializer.extend(keep)
    del g.value_info[:]
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, OUT / f"task145_qarea_s{scale100}.onnx")
print(OUT)
