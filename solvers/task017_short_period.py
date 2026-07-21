#!/usr/bin/env python3
"""Shrink task017 period comparisons from ten samples to a configurable prefix."""

import sys
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task017_palette_trig.onnx"


def main() -> None:
    spec = sys.argv[1]
    positions = ([int(value) for value in spec.split(",")]
                 if "," in spec else list(range(int(spec))))
    width = len(positions)
    if not 1 <= width <= 10:
        raise SystemExit("width must be 1..10")
    model = onnx.load(SOURCE)
    replacements = {
        "pair_left": np.asarray(positions, dtype=np.int64),
        "pair_right": (
            np.arange(4, 10, dtype=np.int64)[:, None]
            + np.asarray(positions, dtype=np.int64)[None, :]
        ),
    }
    kept = []
    for init in model.graph.initializer:
        kept.append(numpy_helper.from_array(replacements[init.name], init.name)
                    if init.name in replacements else init)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    suffix = "_".join(map(str, positions))
    model.graph.name = f"task017_short_period_{suffix}"
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / f"task017_short_period_{suffix}.onnx"
    onnx.save(model, target)
    print(target)


if __name__ == "__main__":
    main()
