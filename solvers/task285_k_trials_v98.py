#!/usr/bin/env python3
"""Build isolated first-TopK size trials from the current v98 task285 model."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task285.onnx"
OUT = Path(__file__).resolve().parent


def main() -> None:
    for k in range(20, 31):
        model = onnx.load(SOURCE)
        for index, item in enumerate(model.graph.initializer):
            if item.name == "k32":
                model.graph.initializer[index].CopyFrom(
                    numpy_helper.from_array(np.asarray([k], dtype=np.int64), "k32")
                )
                break
        del model.graph.value_info[:]
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, OUT / f"task285_v98_k{k}.onnx")


if __name__ == "__main__":
    main()
