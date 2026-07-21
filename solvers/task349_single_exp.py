#!/usr/bin/env python3
"""Single signed-edge plane plus one exponential radius-code plane for task349."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v320_safe191_render" / "task349.onnx"
OUTDIR = Path(__file__).resolve().parent
OUTPUT = OUTDIR / "task349_signed_single_exp.onnx"


def main() -> None:
    OUTDIR.mkdir(exist_ok=True)
    model = onnx.load(SOURCE)
    graph = model.graph
    old = {x.name: numpy_helper.to_array(x) for x in graph.initializer}

    # With left padding one, [-1,+1] is +1 on the left edge, -1 immediately
    # after the right edge, and zero elsewhere.  UINT8 zero-point 128 preserves
    # the signed derivative without an extra cast/tensor.
    edge_w = np.asarray([[[[-1, 1]]]], dtype=np.int8)
    edge_zero = np.asarray(128, dtype=np.uint8)

    # At a left edge, correlate its matching negative right edge at distance
    # 2*r.  The resulting isolated-object codes are 1,3,9,27,81.
    levels = np.asarray([1, 3, 9, 27, 81], dtype=np.int8)
    code_w = np.zeros((1, 1, 1, 11), dtype=np.int8)
    code_w[0, 0, 0, 0] = 127
    code_w[0, 0, 0, 2:11:2] = -levels
    code_b = np.asarray([-127], dtype=np.int32)

    # Reuse the exact five-radius support from the historical model.  Nested
    # rings are decoded by reciprocal powers so code[r] * weight[ring] >= 81
    # exactly on the required support.
    exact = onnx.load(ROOT / "tmp_v98" / "task349.onnx")
    support = numpy_helper.to_array(next(x for x in exact.graph.initializer if x.name == "halo_weight_i8"))[0] != 0
    inverse = np.asarray([81, 27, 9, 3, 1], dtype=np.int8)
    halo_w = np.zeros((1, 1, 11, 20), dtype=np.int8)
    for row in range(11):
        for col in range(20):
            present = np.flatnonzero(support[:, row, col])
            if present.size:
                halo_w[0, 0, row, col] = inverse[present[0]]
    halo_b = np.asarray([-78], dtype=np.int32)  # score >=81 becomes halo value >=3

    removed = {"direct_protected_w__cropped_6", "direct_protected_b", "direct_ring_halo_w", "ep3_halo_b"}
    kept = [x for x in graph.initializer if x.name not in removed]
    kept.extend([
        numpy_helper.from_array(edge_w, "signed_edge_w"),
        numpy_helper.from_array(edge_zero, "signed_edge_zero"),
        numpy_helper.from_array(code_w, "single_exp_code_w"),
        numpy_helper.from_array(code_b, "single_exp_code_b"),
        numpy_helper.from_array(halo_w, "single_exp_halo_w"),
        numpy_helper.from_array(halo_b, "single_exp_halo_b"),
    ])
    del graph.initializer[:]
    graph.initializer.extend(kept)

    detector = next(i for i, node in enumerate(graph.node) if node.output == ["ep3_codes"])
    halo = next(i for i, node in enumerate(graph.node) if node.output == ["halo_u8"])
    nodes = list(graph.node)
    nodes[detector : halo + 1] = [
        helper.make_node(
            "QLinearConv",
            ["ch9_u8", "q349_scale", "q349_x_zero_u8", "signed_edge_w", "q349_scale", "q349_w_zero_i8", "q349_scale", "signed_edge_zero"],
            ["signed_edges"], kernel_shape=[1, 2], pads=[0, 1, 0, 0],
        ),
        helper.make_node(
            "QLinearConv",
            ["signed_edges", "q349_scale", "signed_edge_zero", "single_exp_code_w", "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8", "single_exp_code_b"],
            ["radius_code"], kernel_shape=[1, 11], pads=[0, 0, 0, 10],
        ),
        helper.make_node(
            "QLinearConv",
            ["radius_code", "q349_scale", "q349_x_zero_u8", "single_exp_halo_w", "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8", "single_exp_halo_b"],
            ["halo_u8"], kernel_shape=[11, 20], pads=[5, 14, 5, 5],
        ),
    ]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
