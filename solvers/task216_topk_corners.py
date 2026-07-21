#!/usr/bin/env python3
"""Select task216's four corner candidates with one compact TopK."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v188_pool" / "task216.onnx"
TARGET = HERE / "task216_topk_corners.onnx"

model = onnx.load(SOURCE)
old = list(model.graph.node)

# Keep the scalar-color, corner-map, and flatten prefix.  Replace four ArgMax
# scans plus a 400-cell destructive scatter with a single k=4 selector.
nodes = [deepcopy(node) for node in old[:4]]
nodes.extend(
    [
        helper.make_node(
            "TopK", ["cflat", "corner_k4"], ["corner_values", "idx2d64"],
            axis=1, largest=1, sorted=1,
        ),
        helper.make_node(
            "Cast", ["idx2d64"], ["idx2d__pre_index_narrow"],
            to=TensorProto.INT32,
        ),
        helper.make_node(
            "Squeeze", ["idx2d__pre_index_narrow"], ["idx"], axes=[0],
        ),
    ]
)
nodes.extend(deepcopy(node) for node in old[16:])

del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.extend(
    [numpy_helper.from_array(np.asarray([4], np.int64), "corner_k4")]
)

used = {name for node in nodes for name in node.input if name}
kept = [deepcopy(item) for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
