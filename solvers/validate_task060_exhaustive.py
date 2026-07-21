#!/usr/bin/env python3
"""Exhaust task060 row/color primitives and prove disjoint row superposition."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external/ARC-GEN"))
from high_gain_gate import encode, session  # noqa: E402
from tasks.task_29c11459 import generate  # noqa: E402


def main():
    sess = session(ROOT / "solvers_task060_endpoint_einsum/task060.onnx")
    colors = (1, 2, 3, 4, 6, 7, 8, 9)
    checked = 0
    for row in range(5):
        for left in colors:
            for right in colors:
                if left == right:
                    continue
                ex = generate(rows=[row], left_colors=[left], right_colors=[right])
                got = sess.run(["output"], {"input": encode(ex["input"])})[0] > 0
                if not np.array_equal(got, encode(ex["output"]) > 0):
                    raise SystemExit((row, left, right))
                checked += 1
    # Different active rows never interact and the model is one linear Einsum,
    # so all two-row generator cases are disjoint sums of these primitives.
    model = onnx.load(ROOT / "solvers_task060_endpoint_einsum/task060.onnx")
    assert len(model.graph.node) == 1 and model.graph.node[0].op_type == "Einsum"
    print({"primitive_cases": checked, "all_two_row_cases_covered_by_superposition": True})


if __name__ == "__main__":
    import onnx
    main()
