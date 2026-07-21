#!/usr/bin/env python3
"""Build strict-baseline task205 locator threshold variants."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent

for first in (0.55, 0.60, 0.65, 0.70, 0.75, 0.80):
    for refine in (0.65, 0.70, 0.75, 0.80):
        model = onnx.load(ROOT / "tmp_v87/task205.onnx")
        values = {value.name: value for value in model.graph.initializer}
        values["safe_name_2"].CopyFrom(
            numpy_helper.from_array(np.asarray(first, np.float16), name="safe_name_2")
        )
        values["safe_name_3"].CopyFrom(
            numpy_helper.from_array(np.asarray(refine, np.float32), name="safe_name_3")
        )
        onnx.save(model, OUT / f"task205_ratio_{first:.2f}_{refine:.2f}.onnx")
