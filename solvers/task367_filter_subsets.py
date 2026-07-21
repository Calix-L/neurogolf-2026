#!/usr/bin/env python3
"""Build task367 variants retaining selected seed-detector channels."""

from itertools import combinations
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "filter_subsets"
OUT.mkdir(exist_ok=True)

for count in (1, 2, 3):
    for keep in combinations(range(4), count):
        model = onnx.load(ROOT / "tmp_v93" / "task367.onnx")
        for name in ("Wm", "Bm"):
            item = next(x for x in model.graph.initializer if x.name == name)
            arr = numpy_helper.to_array(item)[list(keep)].copy()
            item.CopyFrom(numpy_helper.from_array(arr, name))
        wcol = next(x for x in model.graph.initializer if x.name == "Wcol")
        wcol.CopyFrom(numpy_helper.from_array(
            np.ones((1, count, 1, 1), np.int8), "Wcol"))
        del model.graph.value_info[:]
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
        path = OUT / f"task367_f{''.join(map(str, keep))}.onnx"
        onnx.save(model, path)
        print(path)
