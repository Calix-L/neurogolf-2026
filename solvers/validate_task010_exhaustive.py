"""Exhaustively validate task010 over every distinct assignment of four heights."""

import itertools
from pathlib import Path

import numpy as np
import onnxruntime as ort


ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "solvers_task010_direct_rank_einsum" / "task010.onnx"


def main() -> None:
    session = ort.InferenceSession(str(MODEL), providers=["CPUExecutionProvider"])
    checked = 0
    for heights in itertools.permutations(range(1, 10), 4):
        inp = np.zeros((1, 10, 30, 30), np.float32)
        expected = np.zeros_like(inp, dtype=bool)
        inp[0, 0, :9, :9] = 1.0
        expected[0, 0, :9, :9] = True
        for bar, height in enumerate(heights):
            col = 2 * bar + 1
            rank = 1 + sum(other > height for other in heights)
            inp[0, 0, 9 - height :9, col] = 0.0
            inp[0, 5, 9 - height :9, col] = 1.0
            expected[0, 0, 9 - height :9, col] = False
            expected[0, rank, 9 - height :9, col] = True
        actual = session.run(["output"], {"input": inp})[0] > 0
        if not np.array_equal(actual, expected):
            raise AssertionError(f"mismatch for heights={heights}: {np.count_nonzero(actual != expected)}")
        checked += 1
    print(f"task010 exhaustive validation passed: {checked} / 3024 legal height assignments")


if __name__ == "__main__":
    main()
