#!/usr/bin/env python3
"""Exact-width task349 detector compressed from five channels to three groups."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v89/task349.onnx"
OUT = Path(__file__).resolve().parent / "task349_three_group.onnx"
model = onnx.load(SOURCE)
graph = model.graph
old_halo = numpy_helper.to_array(
    next(x for x in graph.initializer if x.name == "halo_weight_i8")
)[0] != 0

groups = ((0, 1), (2, 3), (4,))
detector = np.zeros((3, 1, 1, 12), np.int8)
biases = np.full(3, -1, np.int32)
for g, levels in enumerate(groups):
    desired = np.zeros(5, int)
    for local, level in enumerate(levels):
        desired[level] = (1, 11)[local]
    prefix = desired + 1
    previous = 0
    detector[g, 0, 0, 0] = -128
    for radius, target in enumerate(prefix):
        delta = int(target - previous)
        detector[g, 0, 0, 1 + 2 * radius] = delta // 2
        detector[g, 0, 0, 2 + 2 * radius] = delta - delta // 2
        previous = int(target)

halo = np.zeros((1, 3, 11, 20), np.int8)
for g, levels in enumerate(groups):
    weights = (121, 11)
    for row in range(11):
        for col in range(20):
            present = [local for local, level in enumerate(levels)
                       if old_halo[level, row, col]]
            if present:
                halo[0, g, row, col] = weights[min(present)]

removed = {"h_kernel_combined_i8", "h_bias_combined_i32", "halo_weight_i8"}
kept = [x for x in graph.initializer if x.name not in removed]
del graph.initializer[:]
graph.initializer.extend(kept + [
    numpy_helper.from_array(detector, "three_detector_i8"),
    numpy_helper.from_array(biases, "three_detector_bias_i32"),
    numpy_helper.from_array(halo, "three_halo_i8"),
    numpy_helper.from_array(np.asarray([-118], np.int32), "three_halo_bias_i32"),
])
prefix_nodes = list(graph.node[:6])
suffix_nodes = list(graph.node[8:])
nodes = [
    helper.make_node(
        "QLinearConv",
        ["ch9_u8", "q349_scale", "q349_x_zero_u8", "three_detector_i8",
         "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8",
         "three_detector_bias_i32"], ["three_raw"], kernel_shape=[1, 12],
        pads=[0, 1, 0, 10],
    ),
    helper.make_node("Mul", ["three_raw", "ch9_u8"], ["three_codes"]),
    helper.make_node(
        "QLinearConv",
        ["three_codes", "q349_scale", "q349_x_zero_u8", "three_halo_i8",
         "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8",
         "three_halo_bias_i32"], ["halo_u8"], kernel_shape=[11, 20],
        pads=[5, 14, 5, 5],
    ),
]
del graph.node[:]
graph.node.extend(prefix_nodes + nodes + suffix_nodes)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
