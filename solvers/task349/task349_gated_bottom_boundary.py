#!/usr/bin/env python3
"""Single bottom-anchor task349 renderer with exact bottom clipping repair."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v167_batch_exact" / "task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_gated_bottom_boundary.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph

    # Bottom-row width code.  Weight 127 at the output-aligned foreground
    # pixel plus bias -126 folds the old full-canvas foreground Mul into this
    # convolution: every off-object partial prefix is <= 125 and clips to 0.
    run = np.zeros((1, 1, 2, 11), np.int8)
    run[0, 0, 0, 0] = -128
    run[0, 0, 1, 1] = -128
    run[0, 0, 0, 1:] = np.asarray([127, 1, 2, 2, 6, 6, 18, 18, 36, 36], np.int8)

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

    remove = {"direct_protected_w", "direct_protected_b", "direct_ring_halo_w"}
    kept = [x for x in graph.initializer if x.name not in remove]
    kept.extend([
        numpy_helper.from_array(run, "gated_bottom_w"),
        numpy_helper.from_array(np.asarray([-126], np.int32), "gated_bottom_b"),
        numpy_helper.from_array(halo, "bottom_halo_w"),
        numpy_helper.from_array(np.asarray([-249], np.int32), "bottom_halo_b"),
        numpy_helper.from_array(np.asarray(1, np.int32), "one_i32"),
        numpy_helper.from_array(np.asarray([1], np.int64), "shape_one"),
        numpy_helper.from_array(np.asarray([1, 1, 2, 30], np.int64), "scatter_index_shape"),
        numpy_helper.from_array(np.zeros((1, 1, 1, 30), np.uint8), "zero_code_row"),
    ])
    del graph.initializer[:]
    graph.initializer.extend(kept)

    nodes = list(graph.node)
    first = next(i for i, n in enumerate(nodes) if n.output == ["ep3_codes"])
    last = next(i for i, n in enumerate(nodes) if n.output == ["halo_u8"])
    replacement = [
        helper.make_node(
            "QLinearConv",
            ["ch9_u8", "q349_scale", "q349_x_zero_u8", "gated_bottom_w",
             "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8",
             "gated_bottom_b"],
            ["bottom_code"], kernel_shape=[2, 11], pads=[0, 1, 1, 9],
        ),
        helper.make_node(
            "ArgMax", ["valid_row_f"], ["last_valid_i64"], axis=2,
            keepdims=1, select_last_index=1,
        ),
        helper.make_node("Cast", ["last_valid_i64"], ["last_valid_i32"], to=TensorProto.INT32),
        helper.make_node("Add", ["last_valid_i32", "one_i32"], ["next_row_i32"]),
        helper.make_node(
            "Concat", ["last_valid_i32", "next_row_i32"], ["move_rows_i32"], axis=2
        ),
        helper.make_node(
            "Expand", ["move_rows_i32", "scatter_index_shape"], ["move_indices_i32"]
        ),
        helper.make_node("Reshape", ["last_valid_i32", "shape_one"], ["last_valid_index"]),
        helper.make_node(
            "Gather", ["bottom_code", "last_valid_index"], ["boundary_code"], axis=2
        ),
        helper.make_node(
            "Concat", ["zero_code_row", "boundary_code"], ["move_updates"], axis=2
        ),
        helper.make_node(
            "ScatterElements", ["bottom_code", "move_indices_i32", "move_updates"],
            ["corrected_bottom_code"], axis=2,
        ),
        helper.make_node(
            "QLinearConv",
            ["corrected_bottom_code", "q349_scale", "q349_x_zero_u8", "bottom_halo_w",
             "q349_scale", "q349_w_zero_i8", "q349_scale", "q349_x_zero_u8",
             "bottom_halo_b"],
            ["halo_u8"], kernel_shape=[20, 20], pads=[5, 14, 14, 5],
        ),
    ]
    nodes[first:last + 1] = replacement
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
