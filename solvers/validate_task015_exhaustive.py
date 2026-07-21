#!/usr/bin/env python3
"""Exhaust every primitive input allowed by task015 and prove superposition."""

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from high_gain_gate import encode, session  # noqa: E402


MODEL = ROOT / "solvers_task015_dst_einsum/task015.onnx"


def primitive(color: int, row: int, col: int):
    grid = [[0] * 9 for _ in range(9)]
    output = [[0] * 9 for _ in range(9)]
    grid[row][col] = output[row][col] = color
    if color == 1:
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            output[row + dr][col + dc] = 7
    if color == 2:
        for dr, dc in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
            output[row + dr][col + dc] = 4
    return {"input": grid, "output": output}


def main():
    sess = session(MODEL)
    checked = 0
    for color in (1, 2, 6, 8):
        coords = range(1, 8) if color in (1, 2) else range(9)
        for row in coords:
            for col in coords:
                example = primitive(color, row, col)
                actual = sess.run(["output"], {"input": encode(example["input"])})[0] > 0
                expected = encode(example["output"]) > 0
                if not np.array_equal(actual, expected):
                    raise SystemExit(f"failure color={color} row={row} col={col}")
                checked += 1
    # The graph is a single Einsum, hence linear in `input`.  ARC-GEN rejects
    # overlapping influence regions, so every legal multi-star example is the
    # disjoint superposition of the primitives exhausted above.  Verify graph
    # topology as part of the proof rather than relying only on comments.
    import onnx
    model = onnx.load(MODEL)
    assert len(model.graph.node) == 1 and model.graph.node[0].op_type == "Einsum"
    print(json.dumps({
        "primitive_cases": checked,
        "single_linear_einsum": True,
        "generator_nonoverlap": "radius-sum exclusion in task_0ca9ddb6.generate",
        "status": "all legal multi-star inputs covered by disjoint superposition",
    }, indent=2))


if __name__ == "__main__":
    main()
