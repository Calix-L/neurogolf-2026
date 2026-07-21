#!/usr/bin/env python3
"""Repair task202's transposed-orientation deficit total exactly."""

from pathlib import Path

import onnx
import numpy as np
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "solvers_agent_second_repairs/score_task202_orig/task202.onnx")
graph = model.graph

old = next(node for node in graph.node if "rmax" in node.output)
index = next(i for i, node in enumerate(graph.node) if node is old)
graph.node.remove(old)
graph.initializer.extend([
    numpy_helper.from_array(np.array(1, dtype=np.float16), name="one16_exact"),
    helper.make_tensor("axis1_exact", TensorProto.INT64, [1], [1]),
])
graph.node.insert(index, helper.make_node(
    "Max", ["ccnt16", "one16_exact"], ["ccnt_safe_exact"], name="safe_column_counts"))
graph.node.insert(index + 1, helper.make_node(
    "Div", ["csum16", "ccnt_safe_exact"], ["cbase_exact"], name="column_base_colors"))
graph.node.insert(index + 2, helper.make_node(
    "ReduceSum", ["cbase_exact", "axis1_exact"], ["rmax"], keepdims=1,
    name="exact_row_deficit_total"))

del graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
target = HERE / "task202_exact_rdef.onnx"
onnx.save(model, target)
print(target)
