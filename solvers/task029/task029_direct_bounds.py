#!/usr/bin/env python3
"""Compare task029 sample coordinates directly with normalized max bounds."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task029_fp16_detector.onnx"
OUTPUT = HERE / "task029_direct_bounds.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in {"zh_f16", "zw_f16"}:
        continue
    if output == "zh_norm_pre":
        node.input[0] = "maxr_f16"
    elif output == "zw_norm_pre":
        node.input[0] = "maxc_f16"
    elif output == "condR":
        node.input[0] = "rawRn"
    elif output == "condC":
        node.input[0] = "rawCn"
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
