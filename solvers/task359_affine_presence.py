#!/usr/bin/env python3
"""Build direct-output affine classifiers for task359.

The task contains either vertical or horizontal stripes with sparse noise.  A
color is selected at a cell by a high count in one axis.  The two compact
presence vectors suppress the padded part of the fixed 30x30 canvas.  Repeating
an input to variadic Sum supplies an integer coefficient without a counted
initializer or intermediate Mul result.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def build(presence_weight: int, threshold: float) -> onnx.ModelProto:
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["col_counts"], axes=[2], keepdims=1),
        helper.make_node("ReduceSum", ["input"], ["row_counts"], axes=[3], keepdims=1),
        helper.make_node(
            "ReduceMax", ["input"], ["row_present"], axes=[1, 3], keepdims=1
        ),
        helper.make_node(
            "ReduceMax", ["input"], ["col_present"], axes=[1, 2], keepdims=1
        ),
    ]
    inputs = ["col_counts", "row_counts"]
    inputs += ["row_present"] * presence_weight
    inputs += ["col_present"] * presence_weight
    inputs += ["bias"]
    nodes.append(helper.make_node("Sum", inputs, ["output"]))
    graph = helper.make_graph(
        nodes,
        f"task359_affine_presence_w{presence_weight}_t{threshold:g}",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [numpy_helper.from_array(np.array(-threshold, dtype=np.float32), "bias")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=7
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--weight", type=int, required=True)
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(args.weight, args.threshold), args.output)
    print(args.output)


if __name__ == "__main__":
    main()
