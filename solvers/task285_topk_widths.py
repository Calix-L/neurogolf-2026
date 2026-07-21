#!/usr/bin/env python3
"""Build smaller primary-TopK probes for task285."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v185_pool" / "task285.onnx"
HERE = Path(__file__).resolve().parent

HERE.mkdir(parents=True, exist_ok=True)
for width in (16, 20, 24, 27, 28, 29, 30):
    model = onnx.load(SOURCE)
    graph = model.graph
    for index, item in enumerate(graph.initializer):
        if item.name == "k32":
            graph.initializer[index].CopyFrom(
                numpy_helper.from_array(np.asarray([width], np.int64), "k32")
            )
            break
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / f"task285_topk{width}.onnx"
    onnx.save(model, target)
    print(target)
