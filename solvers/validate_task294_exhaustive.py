#!/usr/bin/env python3
"""Exhaust all 7,500 task294 generator parameter combinations."""

import sys
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external/ARC-GEN"))
from high_gain_gate import encode, session  # noqa: E402
from tasks.task_bb43febb import generate  # noqa: E402

MODEL = ROOT / "solvers_task294_dst_einsum/task294.onnx"


def main():
    sess = session(MODEL)
    checked = 0
    for first in range(4, 9):
        for second in range(4, 9):
            for col1 in range(11 - first):
                for col2 in range(11 - second):
                    for mode in range(3):
                        for gravity in range(4):
                            ex = generate(lengths=[first, second], cols=[col1, col2],
                                          mode=mode, gravity=gravity, size=10)
                            actual = sess.run(["output"], {"input": encode(ex["input"])})[0] > 0
                            if not np.array_equal(actual, encode(ex["output"]) > 0):
                                raise SystemExit((first, second, col1, col2, mode, gravity))
                            checked += 1
    print({"exhaustive_cases": checked, "status": "all passed"})


if __name__ == "__main__":
    main()
