#!/usr/bin/env python3
"""Fuse the final peel and two task279 recovery dilations."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def main():
    radius = int(sys.argv[1])
    threshold = int(sys.argv[2])
    model = onnx.load(ROOT / "tmp_v117" / "task279.onnx")
    graph = model.graph
    removed = {"core_7", "neighbor_0", "flood_0", "neighbor_1", "flood_1"}
    old_nodes = [node for node in graph.node if any(name in removed for name in node.output)]
    insert_at = min(list(graph.node).index(node) for node in old_nodes)
    for node in old_nodes:
        graph.node.remove(node)

    size = 2 * radius + 1
    kernel = np.zeros((1, 1, size, size), np.uint8)
    for row in range(size):
        for col in range(size):
            if abs(row - radius) + abs(col - radius) <= radius:
                kernel[0, 0, row, col] = 1
    graph.initializer.extend([
        numpy_helper.from_array(kernel, "tail_fused_k"),
        numpy_helper.from_array(np.array([1 - threshold], np.int32), "tail_fused_b"),
    ])
    nodes = [
        helper.make_node(
            "QLinearConv",
            ["core_6", "scale_f", "zero_u8", "tail_fused_k", "scale_f",
             "zero_u8", "scale_f", "zero_u8", "tail_fused_b"],
            ["tail_reach"], kernel_shape=[size, size],
            pads=[radius, radius, radius, radius], name="peel_and_recover_fused",
        ),
        helper.make_node(
            "Min", ["tail_reach", "blue"], ["flood_1"],
            name="constrain_fused_recovery",
        ),
    ]
    for offset, node in enumerate(nodes):
        graph.node.insert(insert_at + offset, node)

    used = {name for node in graph.node for name in node.input if name}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / f"task279_tail_r{radius}_t{threshold}.onnx"
    onnx.save(model, target)
    print(target)


if __name__ == "__main__":
    main()
