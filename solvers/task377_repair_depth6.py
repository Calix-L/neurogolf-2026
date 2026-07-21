#!/usr/bin/env python3
"""Repair zealous task377 for late column transitions and nesting depth six."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task377.onnx")
graph = model.graph
del graph.value_info[:]


def replace(name, values):
    old = next(value for value in graph.initializer if value.name == name)
    graph.initializer.remove(old)
    graph.initializer.append(numpy_helper.from_array(np.asarray(values), name=name))


# Compare all 29 adjacent cells, not only the first 24.  Rare inner rectangles
# can begin at columns 25--28.
replace("cendA", np.array([30], dtype=np.int64))
replace("cendB", np.array([29], dtype=np.int64))

# Extract one additional transition color (six total including c0).
concat_index = next(i for i, node in enumerate(graph.node) if "cvraw" in node.output)
graph.node.insert(concat_index, helper.make_node(
    "ScatterElements", ["work3", "p4", "one1_u"], ["work4"],
    axis=0, name="mark_p4"))
graph.node.insert(concat_index + 1, helper.make_node(
    "ArgMin", ["work4"], ["p5"], axis=0, keepdims=1, name="find_p5"))
graph.node.insert(concat_index + 2, helper.make_node(
    "Gather", ["dA", "p5"], ["c5"], axis=0, name="gather_c5"))
concat = next(node for node in graph.node if "cvraw" in node.output)
concat.input.append("c5")

# Expand the renderer from five colors / 9x9 to six colors / 11x11.
replace("ar5", np.arange(6, dtype=np.uint8))
replace("iv9", np.arange(11, dtype=np.float16).reshape(1, 1, 11))
replace("dvch", np.arange(6, dtype=np.float16).reshape(1, 6, 1))
replace("vpad3", np.array([0, 0, 0, 0, 0, 19], dtype=np.int64))
replace("sh51", np.array([6, 1], dtype=np.int64))
sh6 = np.eye(6, dtype=np.float16)
sh6[np.arange(1, 6), np.arange(5)] = -1
replace("Sh5", sh6)

onnx.checker.check_model(model, full_check=True)
target = HERE / "task377_zealous_repair_depth6.onnx"
onnx.save(model, target)
print(target)
