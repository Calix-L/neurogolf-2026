#!/usr/bin/env python3
"""Narrow task080's integer-valued FP16 gather-index chain to UINT8."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v170_batch_safe" / "task080.onnx"
OUTPUT = Path(__file__).resolve().parent / "task080_u8_index_chain.onnx"


model = onnx.load(SOURCE)

replacement = {
    "safe_name_21": np.arange(30, dtype=np.uint8).reshape(1, 1, 30),
    "safe_name_24": np.array([10], dtype=np.uint8),
    "safe_name_25": np.array([11], dtype=np.uint8),
}
kept = []
for initializer in model.graph.initializer:
    if initializer.name in replacement:
        kept.append(numpy_helper.from_array(replacement[initializer.name], initializer.name))
    else:
        kept.append(initializer)
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

for node in model.graph.node:
    if node.output and node.output[0] in {"safe_name_80", "safe_name_85"}:
        for attribute in node.attribute:
            if attribute.name == "to":
                attribute.i = TensorProto.UINT8

del model.graph.value_info[:]
try:
    onnx.checker.check_model(model, full_check=True)
except onnx.checker.ValidationError:
    raise
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
