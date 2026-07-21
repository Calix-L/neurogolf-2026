#!/usr/bin/env python3
"""Use modulo-UINT8 subtraction as the period mismatch indicator."""

import sys
from pathlib import Path

import onnx
from onnx import helper


HERE = Path(__file__).resolve().parent
SOURCE = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "task017_short_period_1_2_6.onnx"
OUTPUT = (Path(sys.argv[2]) if len(sys.argv) > 2 else
          HERE / "task017_short_period_sub.onnx")

model = onnx.load(SOURCE)
nodes = list(model.graph.node)
begin = next(i for i, node in enumerate(nodes) if node.output == ["pair_eq"])
end = next(i for i, node in enumerate(nodes) if node.output == ["period_mismatch"])
assert [node.op_type for node in nodes[begin:end + 1]] == [
    "Equal", "Mul", "Where", "ReduceMax"
]
replacement = [
    helper.make_node("Sub", ["pair_a", "pair_b"], ["pair_difference"],
                     name="pair_difference"),
    helper.make_node("ReduceMax", ["pair_difference", "last_axis"],
                     ["period_mismatch"], name="period_mismatch", keepdims=0),
]
del model.graph.node[:]
model.graph.node.extend(nodes[:begin] + replacement + nodes[end + 1:])
used = {value for node in model.graph.node for value in node.input if value}
kept = [init for init in model.graph.initializer if init.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model.graph.name = "task017_short_period_sub"
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
