#!/usr/bin/env python3
"""Encode task173 colors as 1..10 with invalid cells at 0, removing full Mod."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v182_pool" / "task173.onnx"
HERE = Path(__file__).resolve().parent
TARGET = HERE / "task173_shifted_sentinel.onnx"

model = onnx.load(SOURCE)
graph = model.graph

conv = next(node for node in graph.node if "labf" in node.output)
del conv.input[:]
conv.input.extend(["input", "W"])

for node in list(graph.node):
    if "gf_normal" in node.output:
        graph.node.remove(node)
for node in graph.node:
    for index, name in enumerate(node.input):
        if name == "gf_normal":
            node.input[index] = "gf"

for output_name in ("h_nz", "v_nz", "x_nz"):
    current = next(node for node in graph.node if output_name in node.output)
    current.input[1] = "u1"

proto = next(node for node in graph.node if "proto" in node.output)
proto_at = list(graph.node).index(proto)
graph.node.insert(proto_at, onnx.helper.make_node("Greater", ["pcol", "u1"], ["pcol_nz"]))
graph.node.insert(proto_at + 1, onnx.helper.make_node("And", ["cmpl", "pcol_nz"], ["proto_ok"]))
proto.input[0] = "proto_ok"

pad = next(node for node in graph.node if "out30" in node.output)
pad.input[2] = "u0"

col_px = next(node for node in graph.node if "col_px" in node.output)
col_px_at = list(graph.node).index(col_px) + 1
graph.node.insert(col_px_at, onnx.helper.make_node("Gather", ["gf", "i_dr"], ["px_dest_base"], axis=0))
graph.node.insert(col_px_at + 1, onnx.helper.make_node("Greater", ["px_dest_base", "u0"], ["px_dest_valid"]))
graph.node.insert(
    col_px_at + 2,
    onnx.helper.make_node("Where", ["px_dest_valid", "col_px", "u0"], ["col_px_valid"]),
)
fcol = next(node for node in graph.node if "fcol" in node.output)
for index, name in enumerate(fcol.input):
    if name == "col_px":
        fcol.input[index] = "col_px_valid"

arrays = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
arrays["W"] = np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1)
arrays["z10"] = np.zeros(11, np.uint8)
arrays["cls"] = np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1)
arrays["u1"] = np.asarray(1, np.uint8)

used = {name for node in graph.node for name in node.input if name}
del graph.initializer[:]
graph.initializer.extend(
    numpy_helper.from_array(arrays[name], name)
    for name in arrays
    if name in used
)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
