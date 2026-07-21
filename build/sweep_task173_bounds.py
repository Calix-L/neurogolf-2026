#!/usr/bin/env python3
"""Sweep task173 sparse bounds against the fixed scorer set."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

import score


SOURCE = Path("tmp_v262_exact_rolling/task173.onnx")
OUT = Path("task173_bound_sweep")


def replace(model: onnx.ModelProto, name: str, value: np.ndarray) -> None:
    item = next(x for x in model.graph.initializer if x.name == name)
    item.CopyFrom(numpy_helper.from_array(value, name))


OUT.mkdir(exist_ok=True)
for k in range(8, 20):
    for m in range(2, 8):
        model = onnx.load(SOURCE)
        replace(model, "kK", np.asarray([k], np.int64))
        replace(model, "kM", np.asarray([m], np.int64))
        replace(model, "sh4M", np.asarray([4 * m], np.int64))
        replace(model, "shM4", np.asarray([m, 4], np.int64))
        del model.graph.value_info[:]
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        path = OUT / f"task173_k{k}_m{m}.onnx"
        onnx.save(model, path)
        result = score.score_task(173, path, verify_on_data=True)
        if result is not None:
            print(k, m, result, path, flush=True)
