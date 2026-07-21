#!/usr/bin/env python3
"""Keep task175's small scalar modulo chain in INT8 and remove reshapes."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v179_pool" / "task175.onnx"
OUTPUT = Path(__file__).resolve().parent / "task175_int8_scalar_chain.onnx"
REMOVED = {
    "modset_flat32",
    "mod_flat32",
    "modset_flat32__narrow_i32",
    "modset_flat",
    "mod_flat32__narrow_i32",
    "mod_flat",
}

model = onnx.load(SOURCE)
for item in model.graph.initializer:
    if item.name == "three_i32__narrow_i16":
        item.CopyFrom(
            numpy_helper.from_array(np.asarray([3], dtype=np.int8), name=item.name)
        )
    elif item.name == "sentinel99":
        item.CopyFrom(
            numpy_helper.from_array(
                np.asarray([[[[99]]]], dtype=np.int8), name=item.name
            )
        )

nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output in REMOVED:
        continue
    if output in {"mod_i32", "g00_i32"}:
        attr = next(item for item in node.attribute if item.name == "to")
        attr.i = onnx.TensorProto.INT8
    elif output == "sum11":
        node.input[:] = ["raw11", "modset_i32"]
    elif output == "moded11":
        node.input[:] = ["sum11", "mod_i32"]
    elif output == "code12":
        axis = next(item for item in node.attribute if item.name == "axis")
        axis.i = 3
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
