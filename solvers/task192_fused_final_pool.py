#!/usr/bin/env python3
"""Fuse task192's final 20x20 MaxPool and 30x30 zero Pad."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task192.onnx"
OUTPUT = HERE / "task192_fused_final_pool.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
pool = next(node for node in nodes if node.output == ["idx20"])
pad = next(node for node in nodes if node.output == ["idx30"])
pool.output[0] = "idx30"
del pool.attribute[:]
pool.attribute.extend([
    helper.make_attribute("kernel_shape", [2, 2]),
    helper.make_attribute("pads", [1, 1, 11, 11]),
    helper.make_attribute("strides", [1, 1]),
])
nodes.remove(pad)
del model.graph.node[:]
model.graph.node.extend(nodes)
used = {name for node in nodes for name in node.input if name}
kept = [value for value in model.graph.initializer if value.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
