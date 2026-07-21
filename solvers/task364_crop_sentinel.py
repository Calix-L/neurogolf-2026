#!/usr/bin/env python3
"""Crop task364's trailing propagation sentinel row/column into final Pad."""

from pathlib import Path
import sys

import onnx
from onnx import numpy_helper
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v93" / "task364.onnx"
mode = sys.argv[1] if len(sys.argv) > 1 else "both"
OUT = Path(__file__).resolve().parent / f"task364_crop_sentinel_{mode}.onnx"


model = onnx.load(SRC)
front = next(node for node in model.graph.node if node.output == ["F"])
bottom = -11 if mode in {"row", "both"} else -10
right = -9 if mode in {"col", "both"} else -8
next(attr for attr in front.attribute if attr.name == "pads").ints[:] = [0, 0, bottom, right]

pads = next(init for init in model.graph.initializer if init.name == "compact_pads_0")
pads.CopyFrom(numpy_helper.from_array(np.array([
    0, 0, 11 if mode in {"row", "both"} else 10,
    9 if mode in {"col", "both"} else 8,
], np.int64), pads.name))

del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
