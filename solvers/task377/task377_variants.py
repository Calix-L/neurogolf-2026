#!/usr/bin/env python3
"""Build isolated scan-width and renderer-depth repairs for task377."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
SOURCE = ROOT / "external/neurogolf7300/submission7300+" / "task377.onnx"


def replace(graph, name, values):
    old = next(value for value in graph.initializer if value.name == name)
    graph.initializer.remove(old)
    graph.initializer.append(numpy_helper.from_array(np.asarray(values), name=name))


def build(scan: int, depth: int):
    model = onnx.load(SOURCE)
    graph = model.graph
    del graph.value_info[:]
    replace(graph, "cendA", np.array([scan + 1], dtype=np.int64))
    replace(graph, "cendB", np.array([scan], dtype=np.int64))

    if depth == 6:
        concat_index = next(i for i, node in enumerate(graph.node) if "cvraw" in node.output)
        graph.node.insert(concat_index, helper.make_node(
            "ScatterElements", ["work3", "p4", "one1_u"], ["work4"], axis=0))
        graph.node.insert(concat_index + 1, helper.make_node(
            "ArgMin", ["work4"], ["p5"], axis=0, keepdims=1))
        graph.node.insert(concat_index + 2, helper.make_node(
            "Gather", ["dA", "p5"], ["c5"], axis=0))
        next(node for node in graph.node if "cvraw" in node.output).input.append("c5")
        replace(graph, "ar5", np.arange(6, dtype=np.uint8))
        replace(graph, "iv9", np.arange(11, dtype=np.float16).reshape(1, 1, 11))
        replace(graph, "dvch", np.arange(6, dtype=np.float16).reshape(1, 6, 1))
        replace(graph, "vpad3", np.array([0, 0, 0, 0, 0, 19], dtype=np.int64))
        replace(graph, "sh51", np.array([6, 1], dtype=np.int64))
        shift = np.eye(6, dtype=np.float16)
        shift[np.arange(1, 6), np.arange(5)] = -1
        replace(graph, "Sh5", shift)

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / f"task377_scan{scan}_depth{depth}.onnx"
    onnx.save(model, target)
    print(target)


for scan in range(24, 30):
    build(scan, 5)
for scan in (24, 29):
    build(scan, 6)
