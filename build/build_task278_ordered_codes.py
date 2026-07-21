"""Use ordered label codes so task278 halo composition is one Max."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v119/task278.onnx"
OUTPUT = ROOT / "solvers_agent_task278_ordered/task278.onnx"


model = onnx.load(SOURCE)
graph = model.graph
by_output = {node.output[0]: node for node in graph.node}
initializers = {item.name: item for item in graph.initializer}

# Base labels are ordered black=0 < halo=1 < red=2.  This both makes red
# extraction a right shift and lets Max compose halo without an explicit
# background mask.
weights = np.zeros((1, 10, 1, 1), np.float32)
weights[0, 2, 0, 0] = 2.0
initializers["W"].CopyFrom(numpy_helper.from_array(weights, "W"))
initializers["levels"].CopyFrom(
    numpy_helper.from_array(
        np.array([0, 5, 2, 1, 5, 5, 5, 5, 5, 5], np.uint8).reshape(1, 10, 1, 1),
        "levels",
    )
)
graph.initializer.extend([numpy_helper.from_array(np.array(3, np.uint8), "clear")])

red = helper.make_node("BitShift", ["BR", "one"], ["R"], direction="RIGHT")
compose = helper.make_node("Max", ["BR", "halo"], ["cguK"])
pad = deepcopy(by_output["cgu"])
pad.input[2] = "clear"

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
# Preserve the source's accepted static annotations.  The compact source uses
# negative Conv pads as an ORT-supported crop; newer standalone ONNX releases
# reject that attribute during their own shape-inference pass even though the
# competition runtime accepts it.
for value_info in list(graph.value_info):
    if value_info.name in {"Bmask", "G"}:
        graph.value_info.remove(value_info)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
