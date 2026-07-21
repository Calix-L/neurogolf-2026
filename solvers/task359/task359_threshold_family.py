#!/usr/bin/env python3
"""Build constant-margin row+column vote models for task359."""

from pathlib import Path
import onnx
from onnx import TensorProto, helper

root = Path(__file__).resolve().parent
for threshold in range(5, 21):
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["c"], axes=[2], keepdims=1),
        helper.make_node("ReduceSum", ["input"], ["r"], axes=[3], keepdims=1),
        # Graph output is a signed margin.  The competition decodes positive
        # channels, so the final broadcast costs no internal scorer memory.
        helper.make_node("Sum", ["c", "r", "bias"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes, f"task359_threshold_{threshold}",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor("bias", TensorProto.FLOAT, [], [-float(threshold)])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 7
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, root / f"task359_t{threshold}.onnx")
