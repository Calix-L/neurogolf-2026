#!/usr/bin/env python3
"""Remove task092's column restaging with collision-safe reversed TopK lanes.

Valid TopK entries precede invalid entries.  Reversing the five lanes makes all
invalid ScatterElements writes happen first, so a colliding valid column is
always written last.  Invalid writes copy the pre-scatter canvas and are exact
no-ops; valid vertical sticks therefore retain normal overwrite semantics.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "tmp_v94" / "task092.onnx")
graph = model.graph
del graph.value_info[:]

# Remove the column->color staging table and its second TopK.  Its sole purpose
# was to produce collision-safe unique column lanes.
remove_outputs = {f"safe_name_{index}" for index in range(77, 86)}
for node in list(graph.node):
    if remove_outputs.intersection(node.output):
        graph.node.remove(node)

# Reverse both outputs of the original vertical-color TopK.  All derived
# validity, color, endpoint and column tensors then share the same lane order.
graph.initializer.extend([
    helper.make_tensor("rev_start", TensorProto.INT64, [1], [-1]),
    helper.make_tensor("rev_end", TensorProto.INT64, [1], [-6]),
    helper.make_tensor("rev_axis", TensorProto.INT64, [1], [1]),
    helper.make_tensor("rev_step", TensorProto.INT64, [1], [-1]),
])
topk_index = next(i for i, node in enumerate(graph.node)
                  if "safe_name_72" in node.output)
# The source deliberately used unsorted TopK, so valid entries can appear in
# any lane.  Sorting is cost-free and groups all value-1 entries before zeros;
# the reversal below then guarantees invalid lanes precede valid lanes.
vertical_topk = graph.node[topk_index]
for attribute in vertical_topk.attribute:
    if attribute.name == "sorted":
        attribute.i = 1
        break
else:
    vertical_topk.attribute.append(helper.make_attribute("sorted", 1))
graph.node.insert(topk_index + 1, helper.make_node(
    "Slice", ["safe_name_72", "rev_start", "rev_end", "rev_axis", "rev_step"],
    ["v_values_rev"], name="reverse_vertical_values"))
graph.node.insert(topk_index + 2, helper.make_node(
    "Slice", ["safe_name_73", "rev_start", "rev_end", "rev_axis", "rev_step"],
    ["v_colors_rev"], name="reverse_vertical_colors"))

for node in graph.node:
    if node.name in {"reverse_vertical_values", "reverse_vertical_colors"}:
        continue
    for index, name in enumerate(node.input):
        if name == "safe_name_72":
            node.input[index] = "v_values_rev"
        elif name == "safe_name_73":
            node.input[index] = "v_colors_rev"

rewrites = {
    "safe_name_83": "safe_name_74",  # validity
    "safe_name_84": "safe_name_75",  # vertical color
    "safe_name_85": "v_colors_rev",  # color index for row endpoints
    "safe_name_82": "safe_name_76",  # vertical column
}
for node in graph.node:
    for index, name in enumerate(node.input):
        if name in rewrites:
            node.input[index] = rewrites[name]

unused = next(value for value in graph.initializer if value.name == "safe_name_10")
graph.initializer.remove(unused)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task092_direct_vertical_reversed.onnx"
onnx.save(model, target)
print(target)
