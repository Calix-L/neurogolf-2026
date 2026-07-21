#!/usr/bin/env python3
"""Repair task027's rare offset ambiguity with separated row weights."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "external" / "neurogolf7300" / "submission7300+" / "task027.onnx"
OUT_DIR = ROOT / "solvers_agent_task027_row_separator"
OUT = OUT_DIR / "task027.onnx"


def main():
    model = onnx.load(SOURCE)
    rw = np.zeros(30, dtype=np.float32)
    rw[:10] = np.asarray([0, -32, -19, -6, -4, 3, 8, 12, 25, 23], np.float32)
    replacements = {
        "rw": numpy_helper.from_array(rw, "rw"),
        "thr": numpy_helper.from_array(np.asarray(2, np.float32), "thr"),
    }
    initializers = [replacements.get(x.name, x) for x in model.graph.initializer]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    onnx.checker.check_model(model, full_check=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
