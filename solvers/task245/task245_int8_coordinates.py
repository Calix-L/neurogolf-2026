#!/usr/bin/env python3
"""Keep task245's bounded color-three coordinates in INT8 until Slice."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v179_pool" / "task245.onnx"
OUTPUT = Path(__file__).resolve().parent / "task245_int8_coordinates.onnx"
REMOVED = {"c3_y0_i8", "c3_x0_i8"}
COORDS = {"c3_y0", "c3_x0"}
SLICE_COORDS = {"fy0", "fy1", "fx0", "fx1"}

model = onnx.load(SOURCE)
for item in model.graph.initializer:
    if item.name == "const3_i32":
        item.CopyFrom(
            numpy_helper.from_array(np.asarray([3], dtype=np.int8), name=item.name)
        )
    elif item.name == "const13_i32":
        item.CopyFrom(
            numpy_helper.from_array(np.asarray([13], dtype=np.int8), name=item.name)
        )

nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in REMOVED:
        continue
    node.input[:] = [name[:-3] if name in REMOVED else name for name in node.input]
    if output in COORDS:
        attr = next(item for item in node.attribute if item.name == "to")
        attr.i = onnx.TensorProto.INT8
    if output in SLICE_COORDS:
        int8_output = f"{output}_i8"
        node.output[0] = int8_output
        nodes.append(node)
        nodes.append(
            onnx.helper.make_node("Cast", [int8_output], [output], to=onnx.TensorProto.INT32)
        )
        continue
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)
stale = REMOVED | COORDS | SLICE_COORDS
kept_vi = [item for item in model.graph.value_info if item.name not in stale]
del model.graph.value_info[:]
model.graph.value_info.extend(kept_vi)

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
