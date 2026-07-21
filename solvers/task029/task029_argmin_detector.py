#!/usr/bin/env python3
"""Select task029's exact rectangle color by minimum discriminant error."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task029.onnx"
OUTPUT = HERE / "task029_argmin_detector.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "lt":
        nodes.append(helper.make_node("ArgMin", ["err"], ["best_color"], axis=1,
                                      keepdims=0, select_last_index=0))
        nodes.append(helper.make_node("OneHot", ["best_color", "depth10", "hot_values"],
                                      ["valid_f"], axis=-1))
    elif output == "valid_f":
        continue
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

kept = [x for x in model.graph.initializer if x.name != "eps_const"]
kept.extend([
    numpy_helper.from_array(np.asarray(10, dtype=np.int64), "depth10"),
    numpy_helper.from_array(np.asarray([0.0, 1.0], dtype=np.float32), "hot_values"),
])
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
