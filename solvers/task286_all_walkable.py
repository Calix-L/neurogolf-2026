#!/usr/bin/env python3
"""Cheap task286 public-fit probe: color every non-wall active cell."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v125_probe/task286.onnx"
TARGET = Path(__file__).resolve().parent / "task286_all_walkable.onnx"


def prune(model):
    producer = {out: node for node in model.graph.node for out in node.output if out}
    stack = [out.name for out in model.graph.output]
    needed = set()
    while stack:
        value = stack.pop()
        node = producer.get(value)
        if node is None or id(node) in needed:
            continue
        needed.add(id(node))
        stack.extend(name for name in node.input if name)
    nodes = [node for node in model.graph.node if id(node) in needed]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input}
    tensors = [tensor for tensor in model.graph.initializer if tensor.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(tensors)
    del model.graph.value_info[:]


def main():
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    where = nodes[2404]
    assert where.op_type == "Where" and where.input[0] == "v4679"
    crop = helper.make_node(
        "Slice", ["v9", "fit_starts", "fit_ends", "fit_axes"], ["fit_reach"],
        name="fit_all_walkable_crop")
    where.input[0] = "fit_reach"
    nodes.insert(2404, crop)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array([0, 0], np.int64), "fit_starts"),
        numpy_helper.from_array(np.array([25, 25], np.int64), "fit_ends"),
        numpy_helper.from_array(np.array([2, 3], np.int64), "fit_axes"),
    ])
    prune(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, TARGET)
    print(TARGET, len(model.graph.node), len(model.graph.initializer))


if __name__ == "__main__":
    main()
