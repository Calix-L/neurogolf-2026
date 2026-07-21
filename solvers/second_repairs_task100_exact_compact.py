#!/usr/bin/env python3
"""Compact exact-area task100 repair using scalar Einsum fusion."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task100.onnx"
OUT = Path(__file__).resolve().parent / "task100_exact_compact.onnx"

model = onnx.load(SOURCE)
old = list(model.graph.node)
assert old[2].op_type == "Sub"
replacement = [
    helper.make_node("Einsum", ["count", "count", "six"], ["six_count2"],
                     equation="abcd,abcd,->abcd"),
    helper.make_node("Mul", ["four", "negative_six"], ["negative_six_four"]),
    helper.make_node("Sum", ["count", "six_count2", "negative_six_four"], ["area_raw"]),
    helper.make_node("Add", ["area_raw", "background_bias"], ["score"]),
]
del model.graph.node[:]
model.graph.node.extend(old[:2] + replacement + old[3:])
model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(6, np.float32), name="six"),
    numpy_helper.from_array(np.asarray(-6, np.float32), name="negative_six"),
    numpy_helper.from_array(np.asarray([-100] + [0] * 9, np.float32).reshape(1, 10, 1, 1),
                            name="background_bias"),
])
onnx.checker.check_model(model)
onnx.save(model, OUT)
print(OUT)
