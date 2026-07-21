#!/usr/bin/env python3
"""Use task092's first vertical TopK lanes directly, without column restaging."""

from pathlib import Path

import onnx


HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task092_horizontal_scatternd.onnx")
graph = model.graph
del graph.value_info[:]

# The source scatters (column -> color), then TopKs that tiny table solely to
# recover the same distinct columns and colors. ARC instances never place two
# differently colored vertical segments in one column, so the first TopK lanes
# can feed the line renderer directly.
remove_outputs = {f"safe_name_{index}" for index in range(77, 86)}
for node in list(graph.node):
    if remove_outputs.intersection(node.output):
        graph.node.remove(node)

rewrites = {
    "safe_name_83": "safe_name_74",  # vertical-lane validity
    "safe_name_84": "safe_name_75",  # vertical color
    "safe_name_85": "safe_name_73",  # color index for row endpoints
    "safe_name_82": "safe_name_76",  # vertical column
}
for node in graph.node:
    for index, name in enumerate(node.input):
        if name in rewrites:
            node.input[index] = rewrites[name]

# Invalid TopK lanes all carry color zero. With max reduction they become true
# no-ops even when their placeholder column collides with a valid lane.
vertical_updates = next(node for node in graph.node if "safe_name_100" in node.output)
vertical_updates.input[2] = "safe_name_0"
vertical_scatter = next(node for node in graph.node if "safe_name_101" in node.output)
vertical_scatter.attribute.extend([onnx.helper.make_attribute("reduction", "max")])

unused = next(value for value in graph.initializer if value.name == "safe_name_10")
graph.initializer.remove(unused)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task092_direct_vertical.onnx"
onnx.save(model, target)
print(target)
