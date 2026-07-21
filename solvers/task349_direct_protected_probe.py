#!/usr/bin/env python3
"""Fuse task349 endpoint extraction and protected radius coding."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v121_final/task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_direct_protected_rings_v1.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph

    # Window coordinates are [-1, 0, ..., 10].  The -1 coefficient rejects
    # starts inside an existing run.  Required run pixels all have weight 127,
    # so omitting even one cannot be compensated by the 125-point longer-size
    # code.  Each channel is cumulative: radii >=2 activate channel 0 at 126,
    # radii >=4 activate channel 1 at 126, and radius 5 activates channel 2.
    weight = np.zeros((3, 1, 1, 12), dtype=np.int8)
    bias = np.zeros(3, dtype=np.int32)
    for channel, required in enumerate((2, 6, 10)):
        weight[channel, 0, 0, 0] = -128
        weight[channel, 0, 0, 1:1 + required] = 127
        bias[channel] = 1 - 127 * required
        if required < 10:
            weight[channel, 0, 0, 1 + required] = 63
            weight[channel, 0, 0, 2 + required] = 62

    # Decode cumulative size states with nested halo rings.  Earlier channels
    # paint the inner halo shared by all larger radii, so later channels only
    # need to add the newly exposed ring.
    old_model = onnx.load(ROOT / "tmp_v98/task349.onnx")
    old_weight = numpy_helper.to_array(next(
        tensor for tensor in old_model.graph.initializer
        if tensor.name == "halo_weight_i8"
    ))[0] != 0
    halo_weight = np.zeros((1, 3, 11, 20), dtype=np.int8)
    previous = np.zeros_like(old_weight[0])
    for channel, (small, large) in enumerate(((0, 1), (2, 3), (4, 4))):
        small_ring = old_weight[small] & ~previous
        large_ring = old_weight[large] & ~old_weight[small]
        halo_weight[0, channel, small_ring] = 126
        halo_weight[0, channel, large_ring] = 1
        previous = old_weight[large]

    remove = {"ep3_w", "ep3_code_w", "ep3_code_b", "ep3_halo_w"}
    initializers = [tensor for tensor in graph.initializer if tensor.name not in remove]
    initializers.extend([
        numpy_helper.from_array(weight, "direct_protected_w"),
        numpy_helper.from_array(bias, "direct_protected_b"),
        numpy_helper.from_array(halo_weight, "direct_ring_halo_w"),
    ])
    del graph.initializer[:]
    graph.initializer.extend(initializers)

    nodes = list(graph.node)
    first = next(i for i, node in enumerate(nodes) if node.output == ["ep3"])
    last = next(i for i, node in enumerate(nodes) if node.output == ["ep3_codes"])
    nodes[first:last + 1] = [helper.make_node(
        "QLinearConv",
        ["ch9_u8", "q349_scale", "q349_x_zero_u8",
         "direct_protected_w", "q349_scale", "q349_w_zero_i8",
         "q349_scale", "q349_x_zero_u8", "direct_protected_b"],
        ["ep3_codes"],
        kernel_shape=[1, 12],
        pads=[0, 1, 0, 10],
    )]
    halo = next(node for node in nodes if node.output == ["halo_u8"])
    halo.input[3] = "direct_ring_halo_w"
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
