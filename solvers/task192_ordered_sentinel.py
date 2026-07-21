#!/usr/bin/env python3
"""Task192: ordered 0/1/2 sentinel codes remove the fallback mask canvas."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task192.onnx"
OUTPUT = Path(__file__).with_name("task192_ordered_sentinel.onnx")


def replace(model, name, value):
    item = next(item for item in model.graph.initializer if item.name == name)
    item.CopyFrom(numpy_helper.from_array(np.asarray(value), name))


def build():
    model = onnx.load(SOURCE)
    graph = model.graph

    # Conv codes on the top-left 20x20 domain:
    #   colored cell = 1, absent/padding = 0, real black = 2.
    # The 2x2 MaxPool therefore yields one exactly on a colored core.  Zero is
    # neutral in the later expansion pool, eliminating the 19x19 real-domain
    # mask without bleeding background one cell beyond the source boundary.
    weights = np.ones((1, 10, 1, 1), dtype=np.float32)
    weights[:, 0] = 2.0
    replace(model, "w", weights)
    replace(model, "b", np.asarray([0.0], dtype=np.float32))
    replace(model, "colors", np.arange(2, 12, dtype=np.uint8).reshape(10, 1, 1))

    nodes = []
    for node in graph.node:
        if node.output and node.output[0] == "realu":
            continue
        if node.output and node.output[0] == "erodeb":
            node.input[1] = "one_u8"
        if node.output and node.output[0] == "domcode":
            node.output[0] = "domcode_plus1"
        node.input[:] = ["dilNP" if name == "realu" else name for name in node.input]
        nodes.append(node)
        if node.output and node.output[0] == "domcode_plus1":
            nodes.append(onnx.helper.make_node("Add", ["domcode_plus1", "one_u8"], ["domcode"]))
    del graph.node[:]
    graph.node.extend(nodes)

    used = {name for node in graph.node for name in node.input if name}
    kept = [item for item in graph.initializer if item.name in used]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
