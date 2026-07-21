#!/usr/bin/env python3
"""Replace task054 shape-only Reshapes with parameter-free/shared-axis ops."""
from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task054_shape_compact.onnx"
m = onnx.load(ROOT / "tmp_v98" / "task054.onnx")

transpose = {133, 161, 197, 225}
unsqueeze0 = {136, 164}          # (4,) -> (1,4), axes safe_name_33=[0]
unsqueeze1 = {230, 246, 247, 257}  # (4,) -> (4,1), axes safe_name_16=[1]
unsqueeze2 = {250, 251}          # (4,8) -> (4,8,1), axes safe_name_13=[2]
squeeze23 = {254, 255}           # (...,1,1) -> (...), axes safe_name_34=[2,3]

nodes = []
for i, n in enumerate(m.graph.node):
    if i in transpose:
        nodes.append(helper.make_node("Transpose", [n.input[0]], list(n.output), perm=[0, 1, 3, 2]))
    elif i in unsqueeze0:
        nodes.append(helper.make_node("Unsqueeze", [n.input[0], "safe_name_33"], list(n.output)))
    elif i in unsqueeze1:
        nodes.append(helper.make_node("Unsqueeze", [n.input[0], "safe_name_16"], list(n.output)))
    elif i in unsqueeze2:
        nodes.append(helper.make_node("Unsqueeze", [n.input[0], "safe_name_13"], list(n.output)))
    elif i in squeeze23:
        nodes.append(helper.make_node("Squeeze", [n.input[0], "safe_name_34"], list(n.output)))
    elif i == 228:
        # (1,1,4,1,1,1,30) -> (4,30): Flatten at the final axis performs
        # exactly this product split without the [4,30] shape initializer.
        nodes.append(helper.make_node("Flatten", [n.input[0]], list(n.output), axis=6))
    else:
        nodes.append(n)
del m.graph.node[:]
m.graph.node.extend(nodes)
del m.graph.value_info[:]
used = {x for n in m.graph.node for x in n.input}
keep = [x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(keep)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
