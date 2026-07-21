#!/usr/bin/env python3
"""Build task017 variants dropping individual classifier probes."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "drop_probes"
OUT.mkdir(parents=True, exist_ok=True)

for drop in range(9):
    keep = np.asarray([i for i in range(9) if i != drop])
    model = onnx.load(ROOT / "tmp_v94" / "task017.onnx")
    for name in ("candidate_samples", "sample_nd_idx"):
        item = next(x for x in model.graph.initializer if x.name == name)
        arr = numpy_helper.to_array(item)
        axis = 2
        arr = np.take(arr, keep, axis=axis).copy()
        item.CopyFrom(numpy_helper.from_array(arr, name))
    item = next(x for x in model.graph.initializer if x.name == "ones9")
    item.CopyFrom(numpy_helper.from_array(np.ones((8, 1), np.uint8), "ones9"))
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / f"task017_drop{drop}.onnx")
