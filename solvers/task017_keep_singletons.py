#!/usr/bin/env python3
"""Propagate the phase-update singleton axes instead of materializing a Squeeze."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task017_hist6_slice_f16count.onnx"
OUTPUT = HERE / "task017_hist6_singletons.onnx"

model = onnx.load(SOURCE)
drop_outputs = {"phase_updates"}
nodes = [node for node in model.graph.node
         if not any(value in drop_outputs for value in node.output)]
for node in nodes:
    node.input[:] = [
        "phase_observed" if value == "phase_updates" else
        "squeeze_left" if value == "trig_unsqueeze_axes" else value
        for value in node.input
    ]
    if node.output == ["phase_palette"]:
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute("axis", 2),
                               helper.make_attribute("reduction", "max")])
    elif node.output == ["trig_b0_u8"]:
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute("axis", 2)])
    elif node.output == ["trig_palette_features"]:
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute("axis", 3)])
    elif node.output == ["trig_col21"]:
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute("axis", 2)])
    elif node.output == ["trig_col30"]:
        node.input[3] = "trig_phase_axis"
    elif node.output == ["output"]:
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute(
            "equation", "uvwxra,UVWXcb,yzkd,abd->nkrc")])

replaced = []
for init in model.graph.initializer:
    if init.name in {"phase_updates__axes", "trig_unsqueeze_axes"}:
        continue
    if init.name == "positions":
        array = numpy_helper.to_array(init).reshape(1, 1, 21)
        replaced.append(numpy_helper.from_array(array, init.name))
    elif init.name == "phase_seed":
        array = numpy_helper.to_array(init).reshape(1, 1, 9)
        replaced.append(numpy_helper.from_array(array, init.name))
    else:
        replaced.append(init)
replaced.append(numpy_helper.from_array(np.asarray([4], np.int64),
                                        "trig_phase_axis"))

del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.initializer[:]
model.graph.initializer.extend(replaced)
del model.graph.value_info[:]
model.graph.name = "task017_hist6_singletons"
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
