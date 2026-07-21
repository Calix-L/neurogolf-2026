#!/usr/bin/env python3
"""Keep task366's FS/NS/grid tensors 4-D through the final stamp."""
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task366_keep_4d.onnx"
# v99 contains the already-submitted exact ReduceSum-axes initializer fold
# (4 parameter elements) and is otherwise the same semantic baseline.
m = onnx.load(ROOT / "tmp_v99" / "task366.onnx")

redirect = {
    "f_rs111": "f_FS77",
    "f_rs112": "f_NS78",
    "f_rs113": "f_GM32",
    "f_rs528": "f_out514",
}
drop = set(redirect)
nodes=[]
for n in m.graph.node:
    if "f_ncons438" in n.output:
        continue
    if "f_unconsumed439" in n.output:
        n = onnx.helper.make_node(
            "Xor", ["f_ncons350", "f_cons1436"], ["f_unconsumed439"]
        )
    if any(o in drop for o in n.output):
        continue
    for i,x in enumerate(n.input):
        if x in redirect:
            n.input[i]=redirect[x]
    nodes.append(n)
del m.graph.node[:];m.graph.node.extend(nodes);del m.graph.value_info[:]
used={x for n in m.graph.node for x in n.input};keep=[x for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:];m.graph.initializer.extend(keep)
onnx.checker.check_model(m,full_check=True)
onnx.save(m,OUT)
print(OUT)
