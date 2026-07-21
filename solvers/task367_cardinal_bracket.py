#!/usr/bin/env python3
"""Experimental direct gray-boundary bracket detector for task367."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v180_pool" / "task367.onnx"
OUTPUT = Path(__file__).resolve().parent / "task367_cardinal_bracket.onnx"


def n(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def build():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    # Retain compact color decoding and black-channel extraction.
    nodes = old[:4]
    nodes += [
        # 1-black is true for both gray boundaries and the invalid area beyond
        # a variable-sized canvas.  The latter correctly closes clipped boxes.
        n("Sub", ["one_u8", "v_z"], "barrier_u8"),
        n("MaxPool", ["barrier_u8"], "gray_left", kernel_shape=[1, 7],
          pads=[0, 6, 0, 0], strides=[1, 1]),
        n("MaxPool", ["barrier_u8"], "gray_right", kernel_shape=[1, 7],
          pads=[0, 0, 0, 6], strides=[1, 1]),
        n("MaxPool", ["barrier_u8"], "gray_up", kernel_shape=[7, 1],
          pads=[6, 0, 0, 0], strides=[1, 1]),
        n("MaxPool", ["barrier_u8"], "gray_down", kernel_shape=[7, 1],
          pads=[0, 0, 6, 0], strides=[1, 1]),
        n("Min", ["v_z", "gray_left", "gray_right", "gray_up", "gray_down"],
          "inside_u8"),
        n("Equal", ["inside_u8", "one_u8"], "v_fill"),
        n("Pad", ["v_fill", "pad18_pads_21_18", "", "pad18_axes_21_19"],
          "v_pad", mode="constant"),
        n("Where", ["v_pad", "e4", "input"], "output"),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array(1, np.uint8), name="one_u8"),
    ])
    used = {x for nd in nodes for x in nd.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
