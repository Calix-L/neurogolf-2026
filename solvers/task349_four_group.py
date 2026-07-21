#!/usr/bin/env python3
"""Build a four-channel task349 detector by grouping one radius pair."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task349.onnx"
HERE = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("first", type=int, choices=range(5))
    parser.add_argument("second", type=int, choices=range(5))
    args = parser.parse_args()
    assert args.first < args.second
    pair = (args.first, args.second)
    groups = [pair] + [(level,) for level in range(5) if level not in pair]

    model = onnx.load(SOURCE)
    graph = model.graph
    old_halo = numpy_helper.to_array(
        next(item for item in graph.initializer if item.name == "halo_weight_i8"))[0] != 0
    detector = np.zeros((4, 1, 1, 12), np.int8)
    biases = np.full(4, -1, np.int32)
    halo = np.zeros((1, 4, 11, 20), np.int8)
    for group_index, levels in enumerate(groups):
        desired = np.zeros(5, dtype=np.int16)
        for local, level in enumerate(levels):
            desired[level] = (1, 127)[local]
        prefix = desired + 1
        previous = 0
        detector[group_index, 0, 0, 0] = -128
        for level, target in enumerate(prefix):
            delta = int(target - previous)
            detector[group_index, 0, 0, 1 + 2 * level] = delta // 2
            detector[group_index, 0, 0, 2 + 2 * level] = delta - delta // 2
            previous = int(target)
        for row in range(11):
            for col in range(20):
                present = [local for local, level in enumerate(levels)
                           if old_halo[level, row, col]]
                if present:
                    halo[0, group_index, row, col] = (127, 1)[min(present)]

    removed = {"h_kernel_combined_i8", "h_bias_combined_i32", "halo_weight_i8"}
    initializers = [item for item in graph.initializer if item.name not in removed]
    del graph.initializer[:]
    graph.initializer.extend(initializers + [
        numpy_helper.from_array(detector, "four_detector_i8"),
        numpy_helper.from_array(biases, "four_detector_bias_i32"),
        numpy_helper.from_array(halo, "four_halo_i8"),
        numpy_helper.from_array(np.asarray([-124], np.int32), "four_halo_bias_i32"),
    ])
    first = next(node for node in graph.node if node.output[0] == "h_pos_u8")
    first.input[3] = "four_detector_i8"
    first.input[8] = "four_detector_bias_i32"
    second = next(node for node in graph.node if node.output[0] == "halo_u8")
    second.input[3] = "four_halo_i8"
    second.input.append("four_halo_bias_i32")
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output = HERE / f"task349_four_group_{pair[0]}{pair[1]}.onnx"
    onnx.save(model, output)
    print(output)


if __name__ == "__main__":
    main()
