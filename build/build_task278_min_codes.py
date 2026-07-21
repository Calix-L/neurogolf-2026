"""Compose task278 labels with runtime-safe ordered Min codes."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v119/task278.onnx"
OUTPUT = ROOT / "solvers_agent_task278_min/task278.onnx"


model = onnx.load(SOURCE)
graph = model.graph
by_output = {node.output[0]: node for node in graph.node}
initializers = {item.name: item for item in graph.initializer}

# Ordered labels: red=1 < halo=2 < black=4.  BR&1 is then the red mask.
weights = np.zeros((1, 10, 1, 1), np.float32)
weights[0, 0, 0, 0] = 4.0
weights[0, 2, 0, 0] = 1.0
initializers["W"].CopyFrom(numpy_helper.from_array(weights, "W"))
initializers["levels"].CopyFrom(
    numpy_helper.from_array(
        np.array([4, 5, 1, 2, 5, 5, 5, 5, 5, 5], np.uint8).reshape(1, 10, 1, 1),
        "levels",
    )
)
graph.initializer.extend(
    [
        # Stored 0 with weight zero-point 2 is an effective weight of -2,
        # while keeping the QLinearConv entirely in the stable uint8 kernel.
        numpy_helper.from_array(np.array([[[[0]]]], np.uint8), "neg2"),
        numpy_helper.from_array(np.array(2, np.uint8), "iz"),
        numpy_helper.from_array(np.array(4, np.uint8), "four"),
    ]
)

# H=4-2*halo gives the neutral Min operand 4 off-halo and label 2 on-halo.
halo_codes = helper.make_node(
    "QLinearConv",
    ["halo", "qs", "xz", "neg2", "qs", "iz", "qs", "four"],
    ["H"],
)
compose = helper.make_node("Min", ["BR", "H"], ["cguK"])

nodes = [
    by_output["BRf"],
    by_output["BR"],
    by_output["R"],
    by_output["olive"],
    by_output["halo"],
    halo_codes,
    compose,
    by_output["cgu"],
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
    elif value_info.name == "cguK":
        # The new pointwise code tensor H has the same static shape/type.
        clone = deepcopy(value_info)
        clone.name = "H"
        graph.value_info.extend([clone])
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
