#!/usr/bin/env python3
"""Exact task364 refactor: carry the green mask directly and remove tail bias.

The v165 graph encodes cropped background/green as 2/1, takes modulo two to
obtain the green mask, then adds 2/1 back at the tail before a channel LUT.
Once the tail LUT is shifted, both the Mod result and final Add are redundant.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task364.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_direct_mask.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    initializers = {item.name: item for item in model.graph.initializer}

    weights = numpy_helper.to_array(initializers["Wcol2"]).copy()
    expected = np.zeros_like(weights)
    expected[0, 0, 0, 0] = 2.0
    expected[0, 3, 0, 0] = 1.0
    if not np.array_equal(weights, expected):
        raise RuntimeError("unexpected v165 Wcol2 encoding")
    weights[0, 0, 0, 0] = 0.0
    initializers["Wcol2"].CopyFrom(numpy_helper.from_array(weights, "Wcol2"))

    lut = numpy_helper.to_array(initializers["K"]).copy()
    expected_lut = np.array([2, 5, 17, 99, 99, 99, 9, 99, 99, 99], dtype=np.uint8).reshape(10, 1, 1)
    if not np.array_equal(lut, expected_lut):
        raise RuntimeError("unexpected v165 output LUT")
    lut[[0, 1, 2, 6], 0, 0] = [0, 4, 16, 8]
    initializers["K"].CopyFrom(numpy_helper.from_array(lut, "K"))

    nodes = []
    for node in model.graph.node:
        if node.op_type == "Mod" and list(node.input) == ["Fu", "twou"] and list(node.output) == ["Gu"]:
            continue
        if node.op_type == "Add" and list(node.input) == ["SE5", "Fu"] and list(node.output) == ["v1"]:
            continue
        for index, name in enumerate(node.input):
            if name == "Gu":
                node.input[index] = "Fu"
            elif name == "v1":
                node.input[index] = "SE5"
        nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.remove(initializers["twou"])
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
