#!/usr/bin/env python3
"""Merge task118 v3 with baseline for a conservative ambiguity fallback."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def prefixed(model: onnx.ModelProto, prefix: str) -> tuple[list, list]:
    graph = model.graph
    names = set()
    for init in graph.initializer:
        names.add(init.name)
    for node in graph.node:
        names.update(x for x in node.input if x)
        names.update(x for x in node.output if x)
    mapping = {name: prefix + name for name in names if name != "input"}
    initializers = []
    for init in graph.initializer:
        item = onnx.TensorProto()
        item.CopyFrom(init)
        item.name = mapping[init.name]
        initializers.append(item)
    nodes = []
    for node in graph.node:
        item = onnx.NodeProto()
        item.CopyFrom(node)
        item.input[:] = [mapping.get(x, x) for x in item.input]
        item.output[:] = [mapping.get(x, x) for x in item.output]
        if item.name:
            item.name = prefix + item.name
        nodes.append(item)
    return nodes, initializers


candidate = onnx.load(HERE / "candidate_v3" / "task118.onnx")
baseline = onnx.load(ROOT / "tmp_v322_mechanical" / "task118.onnx")
cnodes, cinits = prefixed(candidate, "c_")
bnodes, binits = prefixed(baseline, "b_")
# Operate on the one-channel paint masks and emit one final one-hot output.
# Keeping both solvers' 10-channel outputs would charge another 72 KB.
cnodes = [node for node in cnodes if "c_output" not in node.output]
bnodes = [node for node in bnodes if "b_output" not in node.output]

nodes = cnodes + bnodes + [
    helper.make_node("Not", ["b_mask_b"], ["not_b8"]),
    helper.make_node("Not", ["c_target"], ["not_c8"]),
    helper.make_node("And", ["c_target", "not_b8"], ["cand_only_b"]),
    helper.make_node("And", ["b_mask_b", "not_c8"], ["base_only_b"]),
    helper.make_node("Cast", ["cand_only_b"], ["cand_only_f"], to=TensorProto.FLOAT),
    helper.make_node("Cast", ["base_only_b"], ["base_only_f"], to=TensorProto.FLOAT),
    helper.make_node("ReduceSum", ["cand_only_f"], ["cand_only"], keepdims=0),
    helper.make_node("ReduceSum", ["base_only_f"], ["base_only"], keepdims=0),
    helper.make_node("Greater", ["cand_only", "zero"], ["has_cand_only"]),
    helper.make_node("Equal", ["base_only", "zero"], ["no_base_only"]),
    helper.make_node("And", ["has_cand_only", "no_base_only"], ["strict_superset"]),
    helper.make_node("Equal", ["cand_only", "four"], ["count4"]),
    helper.make_node("Equal", ["cand_only", "five"], ["count5"]),
    helper.make_node("Equal", ["cand_only", "seven"], ["count7"]),
    helper.make_node("Equal", ["cand_only", "nine"], ["count9"]),
    helper.make_node("Sub", ["c_miss2", "c_miss3"], ["miss_delta"]),
    helper.make_node("Abs", ["miss_delta"], ["miss_gap"]),
    helper.make_node("GreaterOrEqual", ["miss_gap", "two"], ["gap2"]),
    helper.make_node("And", ["count7", "gap2"], ["count7_ambiguous"]),
    helper.make_node("Or", ["count4", "count5"], ["count45"]),
    helper.make_node("Or", ["count45", "count9"], ["count459"]),
    helper.make_node("Or", ["count459", "count7_ambiguous"], ["bad_count"]),
    helper.make_node("And", ["strict_superset", "bad_count"], ["fallback"]),
    helper.make_node("Not", ["fallback"], ["keep_candidate"]),
    helper.make_node("And", ["fallback", "b_mask_b"], ["fallback_target"]),
    helper.make_node("And", ["keep_candidate", "c_target"], ["candidate_target"]),
    helper.make_node("Or", ["fallback_target", "candidate_target"], ["final_target"]),
    helper.make_node("Where", ["final_target", "b_onehot8", "input"], ["output"]),
]

inits = cinits + binits + [
    numpy_helper.from_array(np.array([1], np.int64), "axis1"),
    numpy_helper.from_array(np.array([8], np.int64), "s8"),
    numpy_helper.from_array(np.array([9], np.int64), "e9"),
    numpy_helper.from_array(np.array(0, np.float32), "zero"),
    numpy_helper.from_array(np.array(2, np.float32), "two"),
    numpy_helper.from_array(np.array(4, np.float32), "four"),
    numpy_helper.from_array(np.array(5, np.float32), "five"),
    numpy_helper.from_array(np.array(7, np.float32), "seven"),
    numpy_helper.from_array(np.array(9, np.float32), "nine"),
]
graph = helper.make_graph(
    nodes, "task118_semantic_fallback_v4",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
    inits)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
model.ir_version = 8
onnx.checker.check_model(model, full_check=True)
target = HERE / "task118_semantic_fallback_v4lite.onnx"
onnx.save(model, target)
print(target)
