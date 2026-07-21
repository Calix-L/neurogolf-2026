#!/usr/bin/env python3
"""Repair zealous task100 with an exact rectangle-area scalar formula.

The source model computes c=n/48 and F=f/48^2, where n is perimeter
pixel count and f=4*(h^2+w^2-4).  Therefore area/48 is exactly
c + 6*(c*c-F).  This preserves the tiny scalar representation while fixing
the rare 5x5 versus 3x8 ordering failure.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task100.onnx"
OUT = Path(__file__).resolve().parent / "task100_formula_fix.onnx"


def main():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    assert old[2].op_type == "Sub" and list(old[2].input) == ["count", "four"]
    replacement = [
        helper.make_node("Mul", ["count", "count"], ["count2"]),
        helper.make_node("Sub", ["count2", "four"], ["area_delta"]),
        helper.make_node("Mul", ["area_delta", "six"], ["area_extra"]),
        helper.make_node("Add", ["count", "area_extra"], ["area"]),
        helper.make_node("Mul", ["area", "color_mask"], ["score"]),
    ]
    del model.graph.node[:]
    model.graph.node.extend(old[:2] + replacement + old[3:])
    model.graph.initializer.append(numpy_helper.from_array(
        np.asarray(6.0, dtype=np.float32), name="six"))
    model.graph.initializer.append(numpy_helper.from_array(
        np.asarray([0] + [1] * 9, dtype=np.float32).reshape(1, 10, 1, 1),
        name="color_mask"))
    onnx.checker.check_model(model)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
