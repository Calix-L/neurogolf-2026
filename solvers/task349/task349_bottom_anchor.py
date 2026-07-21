#!/usr/bin/env python3
"""Encode task349 radius at each maroon block's bottom-left corner."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v89/task349.onnx"
OUT = Path(__file__).resolve().parent / "task349_bottom_anchor.onnx"

model = onnx.load(SOURCE)
graph = model.graph

# Legal widths 2,4,6,8,10 map to well-separated codes.  The upper kernel row
# sees the current row; the lower row's -128 at the same start suppresses every
# row except the rectangle's bottom row.
run = np.zeros((1, 1, 2, 11), np.int8)
run[0, 0, 0, 0] = -128
run[0, 0, 1, 1] = -128
run[0, 0, 0, 1:] = np.asarray([1, 1, 2, 2, 6, 6, 18, 18, 36, 36], np.int8)

codes = np.asarray([2, 6, 18, 54, 126])
threshold_weights = np.asarray([126, 42, 14, 5, 2], np.int8)
halo = np.zeros((1, 1, 20, 20), np.int8)
for ky in range(20):
    dy = 5 - ky
    for kx in range(20):
        dx = 14 - kx
        levels = [r for r in range(1, 6)
                  if -3 * r + 1 <= dy <= r and -r <= dx <= 3 * r - 1]
        if levels:
            halo[0, 0, ky, kx] = threshold_weights[min(levels) - 1]

removed = {"h_kernel_combined_i8", "h_bias_combined_i32", "halo_weight_i8"}
kept = [x for x in graph.initializer if x.name not in removed]
del graph.initializer[:]
graph.initializer.extend(kept)
graph.initializer.extend([
    numpy_helper.from_array(run, "bottom_run_i8"),
    numpy_helper.from_array(np.asarray([0], np.int32), "bottom_run_bias_i32"),
    numpy_helper.from_array(halo, "bottom_halo_i8"),
    numpy_helper.from_array(np.asarray([-249], np.int32), "bottom_halo_bias_i32"),
])

prefix = list(graph.node[:6])
suffix = list(graph.node[8:])
detector = helper.make_node(
    "QLinearConv",
    ["ch9_u8", "q349_scale", "q349_x_zero_u8", "bottom_run_i8",
     "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8",
     "bottom_run_bias_i32"],
    ["bottom_code_raw"], kernel_shape=[2, 11], pads=[0, 1, 1, 9],
)
at_start = helper.make_node("Mul", ["bottom_code_raw", "ch9_u8"], ["bottom_code"])
halo_node = helper.make_node(
    "QLinearConv",
    ["bottom_code", "q349_scale", "q349_x_zero_u8", "bottom_halo_i8",
     "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8",
     "bottom_halo_bias_i32"],
    ["halo_u8"], kernel_shape=[20, 20], pads=[5, 14, 14, 5],
)
del graph.node[:]
graph.node.extend(prefix + [detector, at_start, halo_node] + suffix)
del graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
