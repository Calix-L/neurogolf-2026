#!/usr/bin/env python3
"""Also fold task216's pre-boundary casts into UINT8 Where masks."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task216_qmatmul_row_sums.onnx"
TARGET = HERE / "task216_qmatmul_where_bounds.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    if node.output and node.output[0] in {"before_w", "before_h"}:
        continue
    if node.output and node.output[0] == "maskw":
        nodes.append(helper.make_node(
            "Where", ["before_w_b", "one_u8", "row_cands"], ["maskw"]
        ))
    elif node.output and node.output[0] == "maskh":
        nodes.append(helper.make_node(
            "Where", ["before_h_b", "one_u8", "col_cands"], ["maskh"]
        ))
    else:
        nodes.append(deepcopy(node))

del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.extend(
    [numpy_helper.from_array(np.asarray(1, np.uint8), "one_u8")]
)

used = {name for node in nodes for name in node.input if name}
kept = [deepcopy(item) for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
produced = {name for node in nodes for name in node.output if name}
kept_vi = [deepcopy(item) for item in model.graph.value_info if item.name in produced]
del model.graph.value_info[:]
model.graph.value_info.extend(kept_vi)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, TARGET)
print(TARGET)
