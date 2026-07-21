#!/usr/bin/env python3
"""Build a complete-stencil semantic repair for NeuroGolf task118."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def cross_kernel(arm: int) -> np.ndarray:
    out = np.zeros((1, 1, 2 * arm + 1, 2 * arm + 1), np.float32)
    out[0, 0, arm, :] = 1
    out[0, 0, :, arm] = 1
    return out


nodes = [
    helper.make_node("Slice", ["input", "s2", "e3", "axis1"], ["red"]),
    helper.make_node("Slice", ["input", "s5", "e6", "axis1"], ["gray"]),
    helper.make_node("Add", ["red", "gray"], ["rg"]),
    helper.make_node("ReduceMax", ["input", "axis1"], ["inside"], keepdims=1),
    helper.make_node("Greater", ["inside", "zero"], ["inside_b"]),
]

for arm in (2, 3):
    pad = [arm, arm, arm, arm]
    suffix = str(arm)
    nodes.extend([
        helper.make_node("Conv", ["red", f"k{arm}"], [f"evidence{suffix}"],
                         pads=pad),
        helper.make_node("Conv", ["rg", f"k{arm}"], [f"allowed{suffix}"],
                         pads=pad),
        helper.make_node("Conv", ["inside", f"k{arm}"], [f"needed{suffix}"],
                         pads=pad),
        helper.make_node("Equal", [f"allowed{suffix}", f"needed{suffix}"],
                         [f"complete{suffix}"]),
        helper.make_node("GreaterOrEqual", [f"evidence{suffix}", "one"],
                         [f"has_red{suffix}"]),
        helper.make_node("Cast", [f"complete{suffix}"], [f"complete_f{suffix}"],
                         to=TensorProto.FLOAT),
        helper.make_node("Mul", [f"evidence{suffix}", f"complete_f{suffix}"],
                         [f"complete_evidence{suffix}"]),
        helper.make_node("MaxPool", [f"complete_evidence{suffix}"], [f"pool{suffix}"],
                         kernel_shape=[11, 11], pads=[5, 5, 5, 5], strides=[1, 1]),
        helper.make_node("Equal", [f"evidence{suffix}", f"pool{suffix}"],
                         [f"localmax{suffix}"]),
        helper.make_node("And", [f"complete{suffix}", f"has_red{suffix}"],
                         [f"candidate0_{suffix}"]),
        helper.make_node("And", [f"candidate0_{suffix}", f"localmax{suffix}"],
                         [f"candidate1_{suffix}"]),
        helper.make_node("And", [f"candidate1_{suffix}", "inside_b"],
                         [f"candidate{suffix}"]),
        helper.make_node("Cast", [f"candidate{suffix}"], [f"candidate_f{suffix}"],
                         to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", [f"candidate_f{suffix}"],
                         [f"candidate_count{suffix}"], keepdims=0),
        helper.make_node("Mul", [f"candidate_f{suffix}", f"evidence{suffix}"],
                         [f"candidate_evidence_map{suffix}"]),
        helper.make_node("ReduceSum", [f"candidate_evidence_map{suffix}"],
                         [f"candidate_evidence{suffix}"], keepdims=0),
        helper.make_node("Conv", [f"candidate_f{suffix}", f"k{arm}"],
                         [f"render_count{suffix}"], pads=pad),
        helper.make_node("Greater", [f"render_count{suffix}", "zero"],
                         [f"render{suffix}"]),
        helper.make_node("Not", [f"render{suffix}"], [f"not_render{suffix}"]),
        helper.make_node("Greater", ["red", "zero"], [f"red_b{suffix}"]),
        helper.make_node("And", [f"red_b{suffix}", f"not_render{suffix}"],
                         [f"miss_b{suffix}"]),
        helper.make_node("Cast", [f"miss_b{suffix}"], [f"miss_f{suffix}"],
                         to=TensorProto.FLOAT),
        helper.make_node("ReduceSum", [f"miss_f{suffix}"], [f"miss{suffix}"],
                         keepdims=0),
    ])

nodes.extend([
    helper.make_node("Less", ["miss2", "miss3"], ["miss2_better"]),
    helper.make_node("Equal", ["miss2", "miss3"], ["miss_tie"]),
    helper.make_node("Less", ["candidate_count2", "candidate_count3"],
                     ["count2_better"]),
    helper.make_node("Equal", ["candidate_count2", "candidate_count3"],
                     ["count_tie"]),
    helper.make_node("GreaterOrEqual", ["candidate_evidence2", "candidate_evidence3"],
                     ["evidence2_better"]),
    helper.make_node("And", ["count_tie", "evidence2_better"], ["tie_use2"]),
    helper.make_node("Or", ["count2_better", "tie_use2"], ["equal_miss_use2"]),
    helper.make_node("And", ["miss_tie", "equal_miss_use2"], ["tied_use2"]),
    helper.make_node("Or", ["miss2_better", "tied_use2"], ["use2"]),
    helper.make_node("And", ["use2", "render2"], ["render2_selected"]),
    helper.make_node("Not", ["use2"], ["use3"]),
    helper.make_node("And", ["use3", "render3"], ["render3_selected"]),
    helper.make_node("Or", ["render2_selected", "render3_selected"], ["render"]),
    helper.make_node("Greater", ["gray", "zero"], ["gray_b"]),
    helper.make_node("And", ["render", "gray_b"], ["target"]),
    helper.make_node("Where", ["target", "onehot8", "input"], ["output"]),
])

initializers = [
    numpy_helper.from_array(cross_kernel(2), "k2"),
    numpy_helper.from_array(cross_kernel(3), "k3"),
    numpy_helper.from_array(np.array(0, np.float32), "zero"),
    numpy_helper.from_array(np.array(1, np.float32), "one"),
    numpy_helper.from_array(np.array([1], np.int64), "axis1"),
    numpy_helper.from_array(np.array([2], np.int64), "s2"),
    numpy_helper.from_array(np.array([3], np.int64), "e3"),
    numpy_helper.from_array(np.array([5], np.int64), "s5"),
    numpy_helper.from_array(np.array([6], np.int64), "e6"),
    numpy_helper.from_array(np.eye(10, dtype=np.float32)[8].reshape(1, 10, 1, 1),
                            "onehot8"),
]

graph = helper.make_graph(
    nodes, "task118_complete_cross", [helper.make_tensor_value_info(
        "input", TensorProto.FLOAT, [1, 10, 30, 30])], [helper.make_tensor_value_info(
        "output", TensorProto.FLOAT, [1, 10, 30, 30])], initializers)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
model.ir_version = 8
onnx.checker.check_model(model, full_check=True)
target = HERE / "task118_complete_cross_v3.onnx"
onnx.save(model, target)
print(target)
