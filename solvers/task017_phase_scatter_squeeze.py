#!/usr/bin/env python3
"""Move phase Squeeze after ScatterElements (21 values -> 9 values)."""

from pathlib import Path

import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task017_hist6_slice_f16count.onnx"
OUTPUT = HERE / "task017_hist6_scatter_squeeze.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    if "phase_updates" in node.output:
        continue
    if "phase_palette" in node.output:
        node.input[2] = "phase_observed"
        node.output[0] = "phase_palette_3d"
        del node.attribute[:]
        node.attribute.extend([
            helper.make_attribute("axis", 2),
            helper.make_attribute("reduction", "max"),
        ])
        nodes.append(node)
        nodes.append(helper.make_node(
            "Squeeze", ["phase_palette_3d", "phase_updates__axes"],
            ["phase_palette"], name="phase_palette_squeeze"))
    elif "trig_col30" in node.output:
        # Gather inherits the two leading singleton dimensions from phases_i64,
        # so the phase axis moves from 1 to 3.  Reuse the existing [3] axes.
        node.input[3] = "squeeze_left"
        nodes.append(node)
    elif "output" in node.output:
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute(
            "equation", "uvnra,UVncb,kd,abd->nkrc")])
        nodes.append(node)
    else:
        nodes.append(node)

initializers = []
for init in model.graph.initializer:
    if init.name == "positions":
        initializers.append(numpy_helper.from_array(
            numpy_helper.to_array(init).reshape(1, 1, 21), init.name))
    elif init.name == "phase_seed":
        initializers.append(numpy_helper.from_array(
            numpy_helper.to_array(init).reshape(1, 1, 9), init.name))
    else:
        initializers.append(init)

del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)
del model.graph.value_info[:]
model.graph.name = "task017_hist6_scatter_squeeze"
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
