"""Compose task278 halo labels by setting one bit in ordered color codes."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v119/task278.onnx"
OUTPUT = ROOT / "solvers_agent_task278_bitwise/task278.onnx"


model = onnx.load(SOURCE)
graph = model.graph
by_output = {node.output[0]: node for node in graph.node}
initializers = {item.name: item for item in graph.initializer}

# clear=0, black=0b010, halo=0b011 and red=0b101.  OR with the halo
# bit changes only black pixels, while red extraction is BR&1.  Keeping clear
# distinct matters for padded cells inside the static 18x18 crop.
weights = np.zeros((1, 10, 1, 1), np.float32)
weights[0, 0, 0, 0] = 2.0
weights[0, 2, 0, 0] = 5.0
initializers["W"].CopyFrom(numpy_helper.from_array(weights, "W"))
initializers["levels"].CopyFrom(
    numpy_helper.from_array(
        np.array([2, 7, 5, 3, 7, 7, 7, 7, 7, 7], np.uint8).reshape(1, 10, 1, 1),
        "levels",
    )
)
red = helper.make_node("BitwiseAnd", ["BR", "one"], ["R"])
compose = helper.make_node("BitwiseOr", ["BR", "halo"], ["cguK"])
pad = deepcopy(by_output["cgu"])
nodes = [
    by_output["BRf"],
    by_output["BR"],
    red,
    by_output["olive"],
    by_output["halo"],
    compose,
    pad,
    by_output["output"],
]
del graph.node[:]
graph.node.extend(nodes)
used = {item for node in nodes for item in node.input if item}
for initializer in list(graph.initializer):
    if initializer.name not in used:
        graph.initializer.remove(initializer)
for value_info in list(graph.value_info):
    if value_info.name in {"Bmask", "G"}:
        graph.value_info.remove(value_info)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
