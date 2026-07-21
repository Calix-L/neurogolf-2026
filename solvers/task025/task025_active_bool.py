#!/usr/bin/env python3
"""Share task025 adjacency validity using a boolean TopK-slot mask."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task025_fused_delta.onnx")
model.graph.initializer.append(numpy_helper.from_array(np.array(0, np.float16), "zero16"))
nodes = list(model.graph.node)
row = next(node for node in nodes if "row_feat" in node.output)
col = next(node for node in nodes if "col_feat" in node.output)
at = min(nodes.index(row), nodes.index(col))
nodes[at:at] = [
    helper.make_node("Greater", ["top_values_3d", "zero16"], ["active_slot_b"]),
    helper.make_node("Cast", ["active_slot_b"], ["active_slot16"], to=TensorProto.FLOAT16),
    helper.make_node("Unsqueeze", ["active_slot16"], ["active_slot3"], axes=[2]),
    helper.make_node("Mul", ["signedadj", "active_slot3"], ["signedadj_active"]),
]
row.input[3] = "signedadj_active"
col.input[2] = "signedadj_active"
nodes = [node for node in nodes if not (set(node.output) & {"signedadj_row", "signedadj_col"})]
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
out = HERE / "task025_fused_delta_active_bool.onnx"
onnx.save(model, out)
print(out)
