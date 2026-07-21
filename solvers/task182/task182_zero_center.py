#!/usr/bin/env python3
"""Remove task182's redundant +128 correlation/output threshold offset."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v175_fastbatch" / "task182.onnx"
OUTPUT = Path(__file__).resolve().parent / "task182_zero_center.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "thr_f16":
        continue
    if output == "thr_u8":
        node.input[0] = "nshape_f16"
    elif output == "dil_b":
        node.op_type = "Greater"
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

used = {name for node in model.graph.node for name in node.input}
kept = [item for item in model.graph.initializer if item.name in used]
for index, item in enumerate(kept):
    if item.name == "yzp":
        kept[index] = numpy_helper.from_array(np.array(1, dtype=np.uint8), "yzp")
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
# Preserve the baseline's exact dynamic-kernel value_info. ONNX's generic
# QLinearConv inference cannot recover the output channel from a runtime
# weight, although the stored shape remains unchanged by this rewrite.
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
