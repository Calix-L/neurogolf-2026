#!/usr/bin/env python3
"""Keep task216's first separable rectangle sum in UINT8."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v188_pool" / "task216.onnx"
TARGET = HERE / "task216_qmatmul_row_sums.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    if node.output and node.output[0] == "rr":
        nodes.append(
            helper.make_node(
                "QLinearMatMul",
                [
                    "row_mask", "x_scale", "x_zp",
                    "color", "x_scale", "x_zp",
                    "x_scale", "x_zp",
                ],
                ["rr_u8"],
            )
        )
    elif node.output and node.output[0] == "rr_u8":
        continue
    else:
        nodes.append(deepcopy(node))

del model.graph.node[:]
model.graph.node.extend(nodes)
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
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
