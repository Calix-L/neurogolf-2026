#!/usr/bin/env python3
"""Replace task134's Not/And/Cast chain with UINT8 Where."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v178_pool" / "task134.onnx"
OUTPUT = Path(__file__).resolve().parent / "task134_where_nonselected.onnx"

model = onnx.load(SOURCE)
model.graph.initializer.append(
    numpy_helper.from_array(np.asarray(0, dtype=np.uint8), name="zero_u8")
)

nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in {"not_m", "ohs_b"}:
        continue
    if output == "ohs_u8":
        nodes.append(onnx.helper.make_node("Cast", ["present"], ["present_u8"], to=2))
        nodes.append(
            onnx.helper.make_node(
                "Where", ["ohm_b", "zero_u8", "present_u8"], ["ohs_u8"]
            )
        )
        continue
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)
kept_vi = [item for item in model.graph.value_info if item.name not in {"not_m", "ohs_b"}]
del model.graph.value_info[:]
model.graph.value_info.extend(kept_vi)

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
