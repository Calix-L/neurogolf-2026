#!/usr/bin/env python3
"""Use opset-18 Pad axes to compact the horizontal ScatterND index pad."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v171_followup" / "task092.onnx"

model = onnx.load(BASE)
model.opset_import[0].version = max(model.opset_import[0].version, 18)
for node, axes_name in [
    (next(x for x in model.graph.node if x.output[0] == "row_any"),
     "v134_axes_092_0"),
    (next(x for x in model.graph.node if x.output[0] == "col_any"),
     "v134_axes_092_1"),
]:
    node.input.append(axes_name)
    keep_attrs = [attr for attr in node.attribute if attr.name != "axes"]
    del node.attribute[:]
    node.attribute.extend(keep_attrs)
pad = next(node for node in model.graph.node if node.output[0] == "hindices")
pad.input[:] = ["hrow64", "h_index_compact_pads", "", "h_index_axis"]
kept = [x for x in model.graph.initializer if x.name != "h_index_pads"]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.initializer.extend([
    numpy_helper.from_array(np.array([2, 0], np.int64), "h_index_compact_pads"),
    numpy_helper.from_array(np.array([3], np.int64), "h_index_axis"),
])
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
target = HERE / "task092_compact_hindex_pad.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
