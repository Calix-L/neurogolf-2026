#!/usr/bin/env python3
"""Decode saturated paint=255 and yellow=1 without a yellow scaling canvas."""

from pathlib import Path

import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v164_task017_broadcast" / "task191.onnx"
OUTPUT = Path(__file__).with_name("task191_saturated_label.onnx")


def build():
    model = onnx.load(SOURCE)
    graph = model.graph
    nodes = []
    for node in graph.node:
        if node.output and node.output[0] == "yellow4_i8":
            continue
        node.input[:] = ["yellow" if name == "yellow4_i8" else name for name in node.input]
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)

    channels = next(item for item in graph.initializer if item.name == "col_idx_i8")
    values = numpy_helper.to_array(channels).copy()
    values.reshape(-1)[4] = 1
    channels.CopyFrom(numpy_helper.from_array(values, "col_idx_i8"))

    used = {name for node in graph.node for name in node.input if name}
    kept = [item for item in graph.initializer if item.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
