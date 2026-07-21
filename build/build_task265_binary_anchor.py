"""Keep task265 anchors binary and form labels with one variadic Sum."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import helper
from onnx import numpy_helper
import numpy as np


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v117/task265.onnx"
OUTPUT = ROOT / "solvers_agent_task265_binary/task265.onnx"


model = onnx.load(SOURCE)
graph = model.graph
by_output = {node.output[0]: node for node in graph.node}

scatter = deepcopy(by_output["anchor2_fixed_u8"])
scatter.input[0] = "anchor_u8"
scatter.output[0] = "anchor_fixed_u8"
expand = deepcopy(by_output["red18_u8"])
expand.input[0] = "anchor_fixed_u8"
expand.output[0] = "red_mask_u8"
# Red and gray cannot overlap: anchors are created only from all-black 2x2
# windows.  Unsigned subtraction therefore assigns compact distinct codes
# black=0, red=1 and gray=255 without first doubling the anchor tensor.
labels = helper.make_node("Sub", ["red_mask_u8", "gray18_u8"], ["color18"])

nodes = [
    by_output["gray18_f32"],
    by_output["gray18_u8"],
    by_output["gray_any_u8"],
    by_output["anchor_u8"],
    by_output["keep_u8"],
    scatter,
    expand,
    labels,
    by_output["color30"],
    by_output["output"],
]
del graph.node[:]
graph.node.extend(nodes)

used = {item for node in nodes for item in node.input if item}
for initializer in list(graph.initializer):
    if initializer.name not in used:
        graph.initializer.remove(initializer)
initializers = {item.name: item for item in graph.initializer}
initializers["channel_ids"].CopyFrom(
    numpy_helper.from_array(
        np.array([0, 4, 1, 4, 4, 255, 4, 4, 4, 4], np.uint8).reshape(1, 10, 1, 1),
        "channel_ids",
    )
)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)

# Diagnostic variant: quantify exactly what the historical one-coordinate
# GatherND/ScatterND guard protects before considering its removal.
diagnostic = onnx.load(OUTPUT)
diag_graph = diagnostic.graph
diag_nodes = []
for node in diag_graph.node:
    if node.output and node.output[0] == "keep_u8":
        continue
    if node.output and node.output[0] == "anchor_fixed_u8":
        continue
    node = deepcopy(node)
    node.input[:] = ["anchor_u8" if item == "anchor_fixed_u8" else item for item in node.input]
    diag_nodes.append(node)
del diag_graph.node[:]
diag_graph.node.extend(diag_nodes)
diag_used = {item for node in diag_nodes for item in node.input if item}
for initializer in list(diag_graph.initializer):
    if initializer.name not in diag_used:
        diag_graph.initializer.remove(initializer)
del diag_graph.value_info[:]
diagnostic = onnx.shape_inference.infer_shapes(diagnostic, strict_mode=True)
onnx.checker.check_model(diagnostic, full_check=True)
onnx.save(diagnostic, OUTPUT.with_name("task265_no_fix.onnx"))
