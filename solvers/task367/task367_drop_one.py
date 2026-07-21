#!/usr/bin/env python3
"""Build task367 main-detector channel ablations for a fast necessity gate."""

from pathlib import Path

import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v319_safe080_table" / "task367.onnx"
HERE = Path(__file__).resolve().parent

for keep in ((0, 1), (0, 2), (1, 2)):
    model = onnx.load(SRC)
    graph = model.graph
    for name in ("Wm", "Bm"):
        item = next(value for value in graph.initializer if value.name == name)
        array = numpy_helper.to_array(item)[list(keep)].copy()
        item.CopyFrom(numpy_helper.from_array(array, name))
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    out = HERE / f"task367_keep_{keep[0]}{keep[1]}.onnx"
    onnx.save(model, out)
    print(out)
