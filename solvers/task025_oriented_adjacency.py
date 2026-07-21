#!/usr/bin/env python3
"""Share task025 adjacency using the active orientation's spatial validity."""

from pathlib import Path
import onnx
from onnx import helper

HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task025_fused_delta.onnx")
nodes = list(model.graph.node)
row = next(node for node in nodes if "row_feat" in node.output)
col = next(node for node in nodes if "col_feat" in node.output)
at = min(nodes.index(row), nodes.index(col))
nodes[at:at] = [
    helper.make_node("Where", ["v_cond3", "valid_col", "valid_row"], ["adj_valid"]),
    helper.make_node("Mul", ["signedadj", "adj_valid"], ["signedadj_oriented"]),
]
row.input[3] = "signedadj_oriented"
col.input[2] = "signedadj_oriented"
nodes = [node for node in nodes if not (set(node.output) & {"signedadj_row", "signedadj_col"})]
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
out = HERE / "task025_fused_delta_oriented_adj.onnx"
onnx.save(model, out)
print(out)
