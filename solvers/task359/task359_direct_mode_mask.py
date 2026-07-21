#!/usr/bin/env python3
"""Build a compact task359 solver using directly broadcast mode masks."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v116/task359.onnx"
OUTPUT = Path(__file__).resolve().parent / "task359_direct_mode_mask.onnx"


source = onnx.load(SOURCE)
input_info = source.graph.input[0]
output_info = source.graph.output[0]
scale = numpy_helper.from_array(np.array(0.99, dtype=np.float32), "near_one")

nodes = [
    helper.make_node("ReduceSum", ["input"], ["col_counts"], axes=[2], keepdims=1),
    helper.make_node("ReduceSum", ["input"], ["row_counts"], axes=[3], keepdims=1),
    helper.make_node("ReduceMax", ["col_counts"], ["col_best"], axes=[1], keepdims=1),
    helper.make_node("ReduceMax", ["row_counts"], ["row_best"], axes=[1], keepdims=1),
    helper.make_node("Mul", ["col_best", "near_one"], ["col_threshold"]),
    helper.make_node("Mul", ["row_best", "near_one"], ["row_threshold"]),
    helper.make_node("Greater", ["col_counts", "col_threshold"], ["col_mode"]),
    helper.make_node("Greater", ["row_counts", "row_threshold"], ["row_mode"]),
    helper.make_node("ReduceSum", ["col_best"], ["pc"], keepdims=0),
    helper.make_node("ReduceSum", ["row_best"], ["pr"], keepdims=0),
    helper.make_node("GreaterOrEqual", ["pc", "pr"], ["vert"]),
    helper.make_node("Where", ["vert", "col_mode", "row_mode"], ["output"]),
]

graph = helper.make_graph(nodes, "task359_direct_mode_mask", [input_info],
                          [output_info], [scale])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
