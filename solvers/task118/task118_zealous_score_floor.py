#!/usr/bin/env python3
"""Suppress task118's low-score random local maxima with a score floor."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task118.onnx")
graph = model.graph

# Scores are multiples of ten.  Off-grid floors cannot equal an original
# score.  Strong examples use 41 to reject random 40-point peaks; globally
# weak examples use 31 so a genuine 40-point cross remains detectable while
# 20-point noise is still suppressed.
graph.initializer.extend([
    helper.make_tensor("score_floor31", TensorProto.UINT8, [], [31]),
    helper.make_tensor("score_floor41", TensorProto.UINT8, [], [41]),
    helper.make_tensor("score_cut40", TensorProto.UINT8, [], [40]),
])
pool_index = next(i for i, node in enumerate(graph.node) if "pool" in node.output)
prefix = [
    helper.make_node("Where", ["useArm2", "m2", "m3"], ["global_score"],
                     name="selected_global_score"),
    helper.make_node("Greater", ["global_score", "score_cut40"], ["strong_score"],
                     name="strong_score_test"),
    helper.make_node("Where", ["strong_score", "score_floor41", "score_floor31"],
                     ["dynamic_floor"], name="choose_score_floor"),
    helper.make_node("Max", ["score", "dynamic_floor"], ["score_floored"],
                     name="apply_score_floor"),
]
for offset, node in enumerate(prefix):
    graph.node.insert(pool_index + offset, node)
pool = next(node for node in graph.node if "pool" in node.output)
pool.input[0] = "score_floored"

onnx.checker.check_model(model, full_check=True)
target = HERE / "task118_zealous_dynamic_floor.onnx"
onnx.save(model, target)
print(target)
