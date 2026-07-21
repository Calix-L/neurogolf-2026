#!/usr/bin/env python3
"""Fix task100's two ordering ambiguities with a tiny perimeter tiebreak."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task100.onnx"
OUT = Path(__file__).resolve().parent / "task100_tiebreak_fix.onnx"


def main():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    assert old[2].op_type == "Sub"
    # q=1/46 makes the only two conflicting dimension pairs exact ties.  The
    # centered-square term selects 5x5 over 3x8 and 4x9 over 5x7, while an
    # exhaustive check of all generator-legal dimension pairs proves no other
    # ordering changes.
    q = np.float32(1 / 46)
    eps = np.float32(0.1)
    center = np.float32(19) * q
    p = next(x for x in model.graph.initializer if x.name == "p")
    p.CopyFrom(numpy_helper.from_array(np.asarray([[q]], np.float32), name="p"))
    replacement = [
        helper.make_node("Sub", ["count", "four"], ["raw_score"]),
        helper.make_node("Sub", ["count", "center"], ["centered"]),
        helper.make_node("Mul", ["centered", "centered"], ["square"]),
        helper.make_node("Mul", ["square", "epsilon"], ["correction"]),
        helper.make_node("Add", ["raw_score", "correction"], ["score"]),
    ]
    del model.graph.node[:]
    model.graph.node.extend(old[:2] + replacement + old[3:])
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(center), name="center"),
        numpy_helper.from_array(np.asarray(eps), name="epsilon"),
    ])
    onnx.checker.check_model(model)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
