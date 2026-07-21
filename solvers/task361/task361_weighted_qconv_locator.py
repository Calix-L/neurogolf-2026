#!/usr/bin/env python3
"""Replace task361's dual MaxPool locator with one weighted UINT8 QLinearConv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v192_pool" / "task361.onnx"
OUTPUT = Path(__file__).resolve().parent / "task361_weighted_qconv_locator.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph

    graph.initializer.extend([
        numpy_helper.from_array(
            np.asarray([[[[6, 6, 1], [6, 6, 1], [1, 1, 1]]]], dtype=np.uint8),
            "locator_w",
        ),
        numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), "locator_scale"),
        numpy_helper.from_array(np.asarray([0, 1, 3], dtype=np.int64), "locator_row_axes"),
        numpy_helper.from_array(np.asarray([0, 1, 2], dtype=np.int64), "locator_col_axes"),
    ])

    first = next(i for i, node in enumerate(graph.node) if "mp3" in node.output)
    last = next(i for i, node in enumerate(graph.node) if "B" in node.output)
    locator = [
        helper.make_node(
            "QLinearConv",
            ["bgu", "locator_scale", "zero_u8", "locator_w", "locator_scale",
             "zero_u8", "locator_scale", "zero_u8"],
            ["locator_cost"],
            name="weighted_square_locator",
        ),
        helper.make_node("ReduceMin", ["locator_cost", "locator_row_axes"], ["row_cost"],
                         keepdims=0, name="locator_row_cost"),
        helper.make_node("ReduceMin", ["locator_cost", "locator_col_axes"], ["col_cost"],
                         keepdims=0, name="locator_col_cost"),
        helper.make_node("ArgMin", ["row_cost"], ["row64"], axis=0, keepdims=0,
                         name="locator_row"),
        helper.make_node("ArgMin", ["col_cost"], ["col64"], axis=0, keepdims=0,
                         name="locator_col"),
        helper.make_node("ReduceMin", ["row_cost"], ["locator_min"], keepdims=0,
                         name="locator_minimum"),
        helper.make_node("Equal", ["locator_min", "zero_u8"], ["any3"],
                         name="locator_is_3x3"),
        helper.make_node("Cast", ["row64"], ["locator_row16"], to=TensorProto.INT16,
                         name="locator_row_i16"),
        helper.make_node("Cast", ["col64"], ["locator_col16"], to=TensorProto.INT16,
                         name="locator_col_i16"),
        helper.make_node("Cast", ["any3"], ["locator_is3_i16"], to=TensorProto.INT16,
                         name="locator_is3_i16"),
        helper.make_node("Add", ["locator_row16", "locator_col16"], ["locator_rc"],
                         name="locator_row_plus_col"),
        helper.make_node("Add", ["locator_rc", "one"], ["locator_base_A"],
                         name="locator_base_A"),
        helper.make_node("Add", ["locator_base_A", "locator_is3_i16"], ["A"],
                         name="locator_A"),
        helper.make_node("Sub", ["locator_col16", "locator_row16"], ["B"],
                         name="locator_B"),
    ]
    rebuilt = list(graph.node[:first]) + locator + list(graph.node[last + 1:])
    del graph.node[:]
    graph.node.extend(rebuilt)

    used = {name for node in graph.node for name in node.input}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
