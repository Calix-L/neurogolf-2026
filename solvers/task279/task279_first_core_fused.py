#!/usr/bin/env python3
"""Fuse task279 blue extraction with the first k-core degree convolution."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def main():
    model = onnx.load(ROOT / "tmp_v117" / "task279.onnx")
    graph = model.graph
    removed = {"blue_f32", "core_0"}
    # Keep the compact uint8 blue crop because both flood constraints need it;
    # only the first degree pass is computed directly from the float input.
    first_core = next(node for node in graph.node if "core_0" in node.output)
    at = list(graph.node).index(first_core)
    graph.node.remove(first_core)

    degree = np.zeros((1, 10, 3, 3), np.float32)
    degree[0, 1, 1, 1] = 3.0
    degree[0, 1, 0, 1] = 1.0
    degree[0, 1, 2, 1] = 1.0
    degree[0, 1, 1, 0] = 1.0
    degree[0, 1, 1, 2] = 1.0
    graph.initializer.append(numpy_helper.from_array(degree, "first_degree_f"))
    nodes = [
        helper.make_node(
            "Conv", ["input", "first_degree_f"], ["first_degree_score"],
            kernel_shape=[3, 3], pads=[1, 1, -13, -13],
            name="extract_blue_and_degree",
        ),
        helper.make_node(
            "QuantizeLinear", ["first_degree_score", "degree_y", "zero_u8"],
            ["core_0"], name="first_core_quantize",
        ),
    ]
    for offset, node in enumerate(nodes):
        graph.node.insert(at + offset, node)

    used = {name for node in graph.node for name in node.input if name}
    for initializer in list(graph.initializer):
        if initializer.name not in used:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / "task279_first_core_fused.onnx"
    onnx.save(model, target)
    print(target)


if __name__ == "__main__":
    main()
