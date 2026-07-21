#!/usr/bin/env python3
"""Fuse task005 ray windows and masked updates."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(exist_ok=True)
OUT = OUTDIR / "task005_pool_where.onnx"
model = onnx.load(ROOT / "tmp_v93" / "task005.onnx")
nodes = list(model.graph.node)

# Replace eight disjoint 3x3 Slice/ReduceMax branches with a 3x3 pooled grid.
first = next(i for i, node in enumerate(nodes) if node.output == ["box_0"])
last = next(i for i, node in enumerate(nodes) if node.output == ["rayC"])
replacement = [
    helper.make_node("MaxPool", ["colreg"], ["ray_grid"],
                     kernel_shape=[3, 3], strides=[4, 4]),
    helper.make_node("Reshape", ["ray_grid", "shape9"], ["ray_grid9"]),
    helper.make_node("Gather", ["ray_grid9", "ray_indices"], ["rayC"], axis=0),
]
nodes[first:last + 1] = replacement

# A masked product with a 0/1 mask is exactly a Where and needs no cast mask.
for node in nodes:
    if node.output == ["lin32"]:
        node.op_type = "Where"
        node.input[:] = ["vall", "lin0", "i32_0"]
        del node.attribute[:]
    elif node.output == ["upd"]:
        node.op_type = "Where"
        node.input[:] = ["vall", "colvec", "xz"]
        del node.attribute[:]
nodes = [node for node in nodes if not (set(node.output) & {"validI", "validU"})]

model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray([9], np.int64), "shape9"),
    numpy_helper.from_array(np.asarray([0, 1, 2, 3, 5, 6, 7, 8], np.int64), "ray_indices"),
])
del model.graph.node[:]
model.graph.node.extend(nodes)

# Backward liveness also removes the 16 obsolete Slice bounds.
needed = {item.name for item in model.graph.output}
live = []
for node in reversed(nodes):
    if any(name in needed for name in node.output if name):
        live.append(node)
        needed.update(name for name in node.input if name)
live.reverse()
del model.graph.node[:]
model.graph.node.extend(live)
kept = [item for item in model.graph.initializer if item.name in needed]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
