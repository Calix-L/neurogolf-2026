#!/usr/bin/env python3
"""Repair task202 when every row/column contains a defect."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task202.onnx"
OUT = Path(__file__).resolve().parent / "task202_exact_totals.onnx"


def main():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    assert old[11].op_type == old[12].op_type == "Div"
    assert old[13].op_type == old[14].op_type == "ReduceMax"
    replacement = [
        old[11],
        old[12],
        helper.make_node("Max", ["rcnt16", "one16"], ["rcnt_safe"]),
        helper.make_node("Div", ["rsum16", "rcnt_safe"], ["rbase"]),
        helper.make_node("Max", ["ccnt16", "one16"], ["ccnt_safe"]),
        helper.make_node("Div", ["csum16", "ccnt_safe"], ["cbase"]),
        # Exact full-row sum is the sum of base colors over active columns;
        # exact full-column sum is the analogous sum over active rows.
        helper.make_node("ReduceSum", ["cbase", "ax1"], ["rmax"], keepdims=1),
        helper.make_node("ReduceSum", ["rbase", "ax0"], ["cmax"], keepdims=1),
    ]
    del model.graph.node[:]
    model.graph.node.extend(old[:11] + replacement + old[15:])
    model.graph.initializer.append(numpy_helper.from_array(
        np.asarray(1, np.float16), name="one16"))
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([0], np.int64), name="ax0"),
        numpy_helper.from_array(np.asarray([1], np.int64), name="ax1"),
    ])
    onnx.checker.check_model(model)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
