#!/usr/bin/env python3
"""Keep task328's size scalar rankful and remove the OneHot view."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task328_broadcast_onehot.onnx"
OUTPUT = HERE / "task328_keepdims_mask.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "total":
        next(a for a in node.attribute if a.name == "keepdims").i = 1
    elif output == "last_vec":
        continue
    elif output == "last_i64_for_oh":
        node.input[0] = "last_s"
    elif output in {"TR_v", "BL_v", "BR_v"}:
        equations = {
            "TR_v": b"nchw,h,abdew->nc",
            "BL_v": b"nchw,abdeh,w->nc",
            "BR_v": b"nchw,abdeh,abdew->nc",
        }
        next(a for a in node.attribute if a.name == "equation").s = equations[output]
    nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

used = {name for node in model.graph.node for name in node.input}
kept = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
