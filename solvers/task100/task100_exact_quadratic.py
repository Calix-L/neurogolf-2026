#!/usr/bin/env python3
"""Restore task100's exact rectangle-area ranking with two compact operations."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "solvers_agent_second_repairs" / "score_candidate" / "task100.onnx")

# With p=1/8, square(count) + count - four is exactly six times the safe
# baseline score count_old + 6*count_old^2 - 6*four_old (p_old=1/48).
p = next(item for item in model.graph.initializer if item.name == "p")
index = list(model.graph.initializer).index(p)
model.graph.initializer.remove(p)
model.graph.initializer.insert(index, numpy_helper.from_array(
    np.array([[1.0 / 8.0]], dtype=np.float32), "p"))

# Zero channel 0 inside both reductions.  This replaces the baseline's scored
# 9-channel Slice with a parameter-only selector and keeps every intermediate
# at the compact candidate's size.
model.graph.initializer.append(numpy_helper.from_array(
    np.array([0.0] + [1.0] * 9, dtype=np.float32), "foreground_channels"))
count_node, four_node = model.graph.node[0], model.graph.node[1]
count_node.input.insert(1, "foreground_channels")
next(a for a in count_node.attribute if a.name == "equation").s = b"nchw,c,ab->ncab"
four_node.input.insert(4, "foreground_channels")
next(a for a in four_node.attribute if a.name == "equation").s = (
    b"nchw,nchv,ncuw,ncuv,c,ab,ab->ncab")

sub_index = next(i for i, node in enumerate(model.graph.node)
                 if node.output and node.output[0] == "score")
old = model.graph.node[sub_index]
replacement = [
    helper.make_node("Mul", ["count", "count"], ["count_square"], name="count_square"),
    helper.make_node("Sub", ["count_square", "four"], ["quadratic_minus_four"],
                     name="quadratic_minus_four"),
    helper.make_node("Add", ["quadratic_minus_four", "count"], ["score"],
                     name="exact_area_score"),
]
nodes = list(model.graph.node[:sub_index]) + replacement + list(model.graph.node[sub_index + 1:])
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
target = HERE / "task100_exact_quadratic.onnx"
onnx.save(model, target)
print(target)
