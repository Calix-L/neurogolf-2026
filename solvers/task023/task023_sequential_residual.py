"""Accumulate task023 removals in the residual instead of a union mask."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v93" / "task023.onnx"
OUTPUT = Path(__file__).resolve().parent / "task023_sequential_residual.onnx"


model = onnx.load(SOURCE)
nodes = list(model.graph.node)

# Each new coverage map may contain overlap counts.  Clip just that map, then
# subtract it from the preceding residual.  The cumulative union tensors were
# used only to construct the next residual, so this saves one 8x8 tensor/round.
replacements = {
    22: helper.make_node("Min", ["r2x", "safe_name_9"], ["r2m"]),
    23: helper.make_node("Sub", ["safe_name_44", "r2m"], ["safe_name_74"]),
    34: helper.make_node("Min", ["r3x", "safe_name_9"], ["r3m"]),
    35: helper.make_node("Sub", ["safe_name_74", "r3m"], ["safe_name_102"]),
    44: helper.make_node("Min", ["r4x", "safe_name_9"], ["r4m"]),
    45: helper.make_node("Sub", ["safe_name_102", "r4m"], ["safe_name_125"]),
}
drop = {24, 36, 46}
new_nodes = []
for index, node in enumerate(nodes):
    if index in drop:
        continue
    new_nodes.append(replacements.get(index, node))

del model.graph.node[:]
model.graph.node.extend(new_nodes)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
