#!/usr/bin/env python3
"""Keep task382's complete renderer boolean and remove its final 20x20 cast."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "tmp_v282_exact_rolling" / "task382.onnx"
OUTPUT = HERE / "task382_bool_renderer.onnx"


model = onnx.load(SOURCE)

# The shift bank is only ever consumed as the final Where condition.  Keeping
# it boolean throughout deletes both uint8 conversion boundaries, most notably
# the full 20x20 Cast immediately before Pad.
for node in model.graph.node:
    if node.output and node.output[0] == "pat":
        node.op_type = "Identity"
        node.input[:] = ["pat_b"]
        del node.attribute[:]
    elif node.output and node.output[0] == "ppad":
        node.input[:] = ["pat", "false_1"]
    elif node.output and node.output[0] == "Tm":
        node.input[:] = ["cckz", "false_1", "T"]
    elif node.output and node.output[0] == "oriented_b":
        node.op_type = "Identity"
        node.input[:] = ["oriented_u"]
        del node.attribute[:]

model.graph.initializer.append(
    numpy_helper.from_array(np.asarray([False], dtype=np.bool_), name="false_1")
)
used = {name for node in model.graph.node for name in node.input}
kept = [init for init in model.graph.initializer if init.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
