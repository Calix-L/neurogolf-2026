#!/usr/bin/env python3
"""Preserve an unpaletted sentinel while task004 moves only modulo-10 colors."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task004.onnx"
OUT = Path(__file__).resolve().parent / "task004_mod_sentinel.onnx"


model = onnx.load(SOURCE)
nodes = list(model.graph.node)
by_output = {out: node for node in nodes for out in node.output}

# Encode valid colors as 0..9 and absent input cells as 10.
init = {item.name: item for item in model.graph.initializer}
init["bc"].CopyFrom(numpy_helper.from_array(np.array([10], np.float32), "bc"))
weights = np.array([[[[color - 10]] for color in range(10)]], np.float32)
init["Wc__cropped_0"].CopyFrom(numpy_helper.from_array(weights, "Wc__cropped_0"))

# raw is 0..9 for real cells and 10 outside the ARC rectangle.  Geometry uses
# raw % 10, so the sentinel behaves like background, but the renderer subtracts
# only moved real colors and therefore leaves sentinel cells untouched.
cast = by_output["vals"]
cast.output[0] = "raw"
mod = helper.make_node("Mod", ["raw", "u10"], ["vals"], fmod=0)
cast_index = nodes.index(cast)
nodes.insert(cast_index + 1, mod)

# Delete validity tracking and feed scalar_out directly to Pad.
nodes = [node for node in nodes if not (set(node.output) & {"valid", "scalar_valid"})]
for node in nodes:
    if node.output and node.output[0] == "stay":
        node.op_type = "BitwiseXor"
        del node.attribute[:]
        node.input[:] = ["raw", "move_vals"]
    if node.op_type == "Pad":
        node.input[0] = "scalar_out"
    if node.op_type == "ReduceMax":
        del node.attribute[:]
        node.input.append("reduce_axes")
        node.attribute.extend([helper.make_attribute("keepdims", 1)])

model.graph.initializer.extend([numpy_helper.from_array(np.array(10, np.uint8), "u10")])
model.graph.initializer.extend([numpy_helper.from_array(np.array([3], np.int64), "reduce_axes")])
model.opset_import[0].version = 18
del model.graph.node[:]
model.graph.node.extend(nodes)
used = {name for node in nodes for name in node.input if name}
kept = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
