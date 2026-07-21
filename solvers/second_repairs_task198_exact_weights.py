#!/usr/bin/env python3
"""Repair task198 with exact room-interior and boundary weights."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task198.onnx"
OUT = Path(__file__).resolve().parent / "task198_exact_weights.onnx"


def main():
    model = onnx.load(SOURCE)
    eps = np.float32(0.1)
    weights = np.zeros((3, 7, 30), np.float32)
    for family, mini in enumerate((3, 4, 5)):
        pitch = mini + 1
        for cell in range(7):
            start = cell * pitch
            stop = start + mini
            weights[family, cell, start:min(stop, 30)] = 1
            if start > 0 and start - 1 < 30:
                weights[family, cell, start - 1] = -eps
            if stop < 30:
                weights[family, cell, stop] = -eps
    threshold = np.asarray([9, 16, 25], np.float32) - eps / 2
    next(x for x in model.graph.initializer if x.name == "rm32").CopyFrom(
        numpy_helper.from_array(weights, name="rm32"))
    next(x for x in model.graph.initializer if x.name == "thrf").CopyFrom(
        numpy_helper.from_array(threshold, name="thrf"))
    onnx.checker.check_model(model)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
