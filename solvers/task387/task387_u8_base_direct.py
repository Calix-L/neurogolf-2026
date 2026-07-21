#!/usr/bin/env python3
"""Build task387's rectangular base directly in uint8."""

from pathlib import Path
import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "tmp_v97" / "task387.onnx")
graph = model.graph

and_node = next(node for node in graph.node if "base2d_b" in node.output)
cast_node = next(node for node in graph.node if "base2d" in node.output)
insert_at = next(i for i, node in enumerate(graph.node) if node is and_node)
graph.node.remove(and_node)
graph.node.remove(cast_node)
replacement = [
    helper.make_node("Cast", ["rmask_c"], ["rmask_u8"], to=TensorProto.UINT8,
                     name="row_mask_u8"),
    helper.make_node("Cast", ["cmask_b"], ["cmask_u8"], to=TensorProto.UINT8,
                     name="column_mask_u8"),
    helper.make_node("Mul", ["rmask_u8", "cmask_u8"], ["base2d"],
                     name="rectangular_base_u8"),
]
for offset, node in enumerate(replacement):
    graph.node.insert(insert_at + offset, node)
for value in list(graph.value_info):
    if value.name == "base2d_b":
        graph.value_info.remove(value)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task387_u8_base_direct.onnx"
onnx.save(model, target)
print(target)
