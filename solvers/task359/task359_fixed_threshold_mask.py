#!/usr/bin/env python3
"""Build compact task359 variants with a fixed dominant-count threshold."""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v116/task359.onnx"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--threshold", type=float, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    source = onnx.load(SOURCE)
    input_info = source.graph.input[0]
    output_info = helper.make_tensor_value_info(
        "output", onnx.TensorProto.UINT8, [1, 10, 30, 30])
    threshold = numpy_helper.from_array(
        np.array(args.threshold, dtype=np.float32), "threshold")

    nodes = [
        helper.make_node("ReduceSum", ["input"], ["col_counts"], axes=[2], keepdims=1),
        helper.make_node("ReduceSum", ["input"], ["row_counts"], axes=[3], keepdims=1),
        helper.make_node("ReduceMax", ["col_counts"], ["col_best"], axes=[1], keepdims=1),
        helper.make_node("ReduceMax", ["row_counts"], ["row_best"], axes=[1], keepdims=1),
        helper.make_node("Greater", ["col_counts", "threshold"], ["col_mode"]),
        helper.make_node("Greater", ["row_counts", "threshold"], ["row_mode"]),
        helper.make_node("Cast", ["col_mode"], ["col_mode_u8"], to=onnx.TensorProto.UINT8),
        helper.make_node("Cast", ["row_mode"], ["row_mode_u8"], to=onnx.TensorProto.UINT8),
        helper.make_node("ReduceSum", ["col_best"], ["pc"], keepdims=0),
        helper.make_node("ReduceSum", ["row_best"], ["pr"], keepdims=0),
        helper.make_node("GreaterOrEqual", ["pc", "pr"], ["vert"]),
        helper.make_node("Where", ["vert", "col_mode_u8", "row_mode_u8"], ["output"]),
    ]
    graph = helper.make_graph(nodes, "task359_fixed_threshold_mask", [input_info],
                              [output_info], [threshold])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    onnx.checker.check_model(model, full_check=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
