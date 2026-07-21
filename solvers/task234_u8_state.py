#!/usr/bin/env python3
"""Use int8 for task234's discrete selector/state propagation."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
model = onnx.load(ROOT / "tmp_v98" / "task234.onnx")
graph = model.graph

replacement = {
    "idxf": np.arange(30, dtype=np.int8),
    "e0h": np.asarray([[1, 0, 0, 0, 0, 0, 0, 0, 0, 0]], dtype=np.int8),
    "ONEh": np.asarray(1, dtype=np.int8),
}
for initializer in graph.initializer:
    if initializer.name in replacement:
        initializer.CopyFrom(numpy_helper.from_array(
            replacement[initializer.name], name=initializer.name))

for node in graph.node:
    if node.op_type == "Cast" and any(
            attribute.name == "to" and attribute.i == TensorProto.FLOAT16
            for attribute in node.attribute):
        for attribute in node.attribute:
            if attribute.name == "to":
                attribute.i = TensorProto.INT8

# Narrow integer arithmetic and Einsum are admitted from the newer schema.
for opset in model.opset_import:
    if opset.domain in {"", "ai.onnx"}:
        opset.version = 18

graph.initializer.append(numpy_helper.from_array(
    np.asarray([1], dtype=np.int64), name="axis1"))
for node in graph.node:
    if node.op_type == "Unsqueeze":
        node.input.append("axis1")
        del node.attribute[:]

# ReduceSum and ORT's Einsum kernel do not accept int8. Cast only at the two
# selector sums and at the final three-input Einsum, keeping the rest narrow.
rebuilt = []
for node in list(graph.node):
    post_nodes = []
    if node.op_type == "ReduceSum":
        node.input.append("axis1")
        for attribute in list(node.attribute):
            if attribute.name == "axes":
                node.attribute.remove(attribute)
        if node.input[0] in {"cast_37", "cast_39"}:
            source = node.input[0]
            widened = source + "_sumh"
            rebuilt.append(helper.make_node(
                "Cast", [source], [widened], to=TensorProto.FLOAT16,
                name=widened))
            node.input[0] = widened
            narrow_output = node.output[0]
            node.output[0] = narrow_output + "_sumh"
            post_nodes.append(helper.make_node(
                "Cast", [node.output[0]], [narrow_output], to=TensorProto.INT8,
                name=narrow_output + "_sumi8"))
    if node.op_type == "Einsum" and node.output[0] == "output":
        for index, source in enumerate(list(node.input)):
            widened = source + "_outh"
            rebuilt.append(helper.make_node(
                "Cast", [source], [widened], to=TensorProto.FLOAT16,
                name=widened))
            node.input[index] = widened
    rebuilt.append(node)
    rebuilt.extend(post_nodes)
del graph.node[:]
graph.node.extend(rebuilt)

# ORT 1.24 lacks Where(int8). Select the original boolean masks first, then
# cast only the two selected results instead of casting all four alternatives.
rewritten = []
bool_source = {
    "cast_33": "greater_32",
    "cast_35": "greater_34",
    "cast_65": "and_64",
    "cast_85": "and_84",
}
for node in list(graph.node):
    if node.op_type == "Cast" and node.output[0] in bool_source:
        continue
    if node.op_type == "Where" and node.output[0] in {"where_88", "where_89"}:
        condition, if_true, if_false = node.input
        narrow_output = node.output[0]
        bool_output = narrow_output + "_bool"
        difference = narrow_output + "_xor"
        selected = narrow_output + "_selected"
        rewritten.append(helper.make_node(
            "Xor", [bool_source[if_true], bool_source[if_false]],
            [difference], name=difference))
        rewritten.append(helper.make_node(
            "And", [condition, difference], [selected], name=selected))
        rewritten.append(helper.make_node(
            "Xor", [bool_source[if_false], selected], [bool_output], name=bool_output))
        rewritten.append(helper.make_node(
            "Cast", [bool_output], [narrow_output], to=TensorProto.INT8,
            name=narrow_output))
    else:
        rewritten.append(node)
del graph.node[:]
graph.node.extend(rewritten)

# Counts are integral, so >=2 is exactly >1 and can share ONEf.
compact = []
for node in list(graph.node):
    if node.op_type == "GreaterOrEqual" and node.input[1] == "TWOf":
        node.op_type = "Greater"
        node.input[1] = "ONEf"
    compact.append(node)
del graph.node[:]
graph.node.extend(compact)

used = {name for node in graph.node for name in node.input}
for initializer in list(graph.initializer):
    if initializer.name not in used:
        graph.initializer.remove(initializer)

for value in graph.value_info:
    if value.type.tensor_type.elem_type == TensorProto.FLOAT16:
        value.type.tensor_type.elem_type = TensorProto.INT8
graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT16

onnx.checker.check_model(model, full_check=True)
target = HERE / "task234_i8_state.onnx"
onnx.save(model, target)
print(target)
