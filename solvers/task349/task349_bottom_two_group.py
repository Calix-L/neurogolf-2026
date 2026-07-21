#!/usr/bin/env python3
"""Two-channel bottom-anchor encoding for task349 object radii."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v93" / "task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_bottom_two_group.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    groups = ((0, 1, 2), (3, 4))
    # Ratio 11 dominates the generator's at-most-six objects, preventing
    # sub-threshold tails from several smaller objects summing to a halo.
    codes_by_local = (1, 11, 121)
    weights_by_local = (121, 11, 1)

    detector = np.zeros((2, 1, 2, 11), np.int8)
    detector[:, 0, 0, 0] = -128
    detector[:, 0, 1, 1] = -128
    for group_index, levels in enumerate(groups):
        desired = np.zeros(5, dtype=np.int16)
        for local, level in enumerate(levels):
            desired[level] = codes_by_local[local]
        previous = 0
        for level, target in enumerate(desired):
            delta = int(target - previous)
            detector[group_index, 0, 0, 1 + 2 * level] = delta // 2
            detector[group_index, 0, 0, 2 + 2 * level] = delta - delta // 2
            previous = int(target)

    halo = np.zeros((1, 2, 20, 20), np.int8)
    for ky in range(20):
        dy = 5 - ky
        for kx in range(20):
            dx = 14 - kx
            for group_index, levels in enumerate(groups):
                present = [local for local, level in enumerate(levels)
                           if -3 * (level + 1) + 1 <= dy <= level + 1
                           and -(level + 1) <= dx <= 3 * (level + 1) - 1]
                if present:
                    halo[0, group_index, ky, kx] = weights_by_local[min(present)]

    removed = {"h_kernel_combined_i8", "h_bias_combined_i32", "halo_weight_i8"}
    kept = [item for item in graph.initializer if item.name not in removed]
    del graph.initializer[:]
    graph.initializer.extend(kept + [
        numpy_helper.from_array(detector, "bottom2_detector_i8"),
        numpy_helper.from_array(np.zeros(2, np.int32), "bottom2_detector_bias_i32"),
        numpy_helper.from_array(halo, "bottom2_halo_i8"),
        numpy_helper.from_array(np.asarray([-118], np.int32), "bottom2_halo_bias_i32"),
    ])

    prefix = list(graph.node[:6])
    suffix = list(graph.node[8:])
    nodes = [
        helper.make_node(
            "QLinearConv",
            ["ch9_u8", "q349_scale", "q349_x_zero_u8", "bottom2_detector_i8",
             "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8",
             "bottom2_detector_bias_i32"],
            ["bottom2_raw"], kernel_shape=[2, 11], pads=[0, 1, 1, 9],
        ),
        helper.make_node("Mul", ["bottom2_raw", "ch9_u8"], ["bottom2_codes"]),
        helper.make_node(
            "QLinearConv",
            ["bottom2_codes", "q349_scale", "q349_x_zero_u8", "bottom2_halo_i8",
             "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8",
             "bottom2_halo_bias_i32"],
            ["halo_u8"], kernel_shape=[20, 20], pads=[5, 14, 14, 5],
        ),
    ]
    del graph.node[:]
    graph.node.extend(prefix + nodes + suffix)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
