#!/usr/bin/env python3
"""Trial: replace task173's F16 global TopK with one UINT8 row MaxPool."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SOURCE = Path("tmp_v262_exact_rolling/task173.onnx")
OUTPUT = Path("candidate_task173_rowmax.onnx")


model = onnx.load(SOURCE)
old = list(model.graph.node)
nodes = list(old[:3])
nodes.extend(
    [
        helper.make_node(
            "MaxPool", ["g4"], ["rowmax4", "rowpos4"],
            kernel_shape=[1, 26], strides=[1, 26],
        ),
        helper.make_node("Reshape", ["rowmax4", "sh25"], ["pcol"]),
        helper.make_node("Reshape", ["rowpos4", "sh25"], ["pp"]),
        helper.make_node("Cast", ["pp"], ["pos"], to=TensorProto.INT32),
        helper.make_node("Cast", ["pcol"], ["pci"], to=TensorProto.INT32),
    ]
)
nodes.extend(old[8:])
del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.extend(
    [numpy_helper.from_array(np.asarray([25], np.int64), "sh25")]
)
used = {name for node in model.graph.node for name in node.input if name}
kept = [x for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
