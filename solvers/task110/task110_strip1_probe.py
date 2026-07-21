"""Probe whether one intact-border column suffices for period detection.

This is experimental until it passes both the fixed corpus and a large fresh
generator test; the frozen compact-safe model is never modified.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task110_compact_safe.onnx"
OUT = HERE / "task110_strip1_probe.onnx"


def main():
    model = onnx.load(SRC)
    for initializer in model.graph.initializer:
        if initializer.name == "scol_e":
            initializer.CopyFrom(
                numpy_helper.from_array(np.array([1], dtype=np.int64), "scol_e")
            )
            break
    else:
        raise RuntimeError("scol_e initializer not found")

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
