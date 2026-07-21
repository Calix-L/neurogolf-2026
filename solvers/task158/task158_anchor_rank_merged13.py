#!/usr/bin/env python3
"""Merge task158 anchor-rank channels 1 and 3 into one separator."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task158_anchor_rank_023.onnx"
OUTPUT = HERE / "task158_anchor_rank_02m13.onnx"

model = onnx.load(SOURCE)
weight = next(item for item in model.graph.initializer if item.name == "anchor_rank_w")
bias = next(item for item in model.graph.initializer if item.name == "anchor_rank_b")
weights = numpy_helper.to_array(weight).copy()
biases = numpy_helper.to_array(bias).copy()

# Exact fixed-state separator for the union of original rank groups 1 and 3.
# A scale of 31 keeps the -4 coefficients inside INT8. Bias 129 corresponds
# to decision offset 160 plus the fitted intercept -1 times scale 31.
merged = np.asarray([-1, 1, -4, 1, -4, 1, -4, 1, 1], dtype=np.int8)
weights[2, 0] = (merged.astype(np.int16) * 31).astype(np.int8).reshape(3, 3)
biases[2] = np.int32(129)
weight.CopyFrom(numpy_helper.from_array(weights, weight.name))
bias.CopyFrom(numpy_helper.from_array(biases, bias.name))

onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
