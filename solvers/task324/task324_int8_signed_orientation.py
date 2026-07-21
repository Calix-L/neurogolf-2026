#!/usr/bin/env python3
"""Pack task324's two diagonal orientations into one centered uint8 channel."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v319_safe080_table" / "task324.onnx"
OUTPUT = HERE / "task324_int8_signed_orientation.onnx"

model = onnx.load(SOURCE)
inits = {item.name: item for item in model.graph.initializer}
w1 = numpy_helper.to_array(inits["diag_stage1"])
w2 = numpy_helper.to_array(inits["diag_stage2"])

# +1 represents the NW/SE orientation and -1 the NE/SW orientation.
signed1 = (w1[0:1].astype(np.int16) - w1[1:2].astype(np.int16)).astype(np.int8)
signed2 = (w2[:, 0:1].astype(np.int16) - w2[:, 1:2].astype(np.int16)).astype(np.int8)

kept = [x for x in model.graph.initializer if x.name not in {"diag_stage1", "diag_stage2"}]
kept.extend([
    numpy_helper.from_array(signed1, "diag_stage1_signed_i8"),
    numpy_helper.from_array(signed2, "diag_stage2_signed_i8"),
    numpy_helper.from_array(np.asarray(0, dtype=np.int8), "zero_i8"),
    numpy_helper.from_array(np.asarray(128, dtype=np.uint8), "center_u8"),
])
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

first = next(n for n in model.graph.node if n.output and n.output[0] == "diag_pair")
second = next(n for n in model.graph.node if n.output and n.output[0] == "line_score")
threshold = next(n for n in model.graph.node if n.output and n.output[0] == "line_any")

first.input[:] = [
    "dot_u8", "one_f32", "zero_u8",
    "diag_stage1_signed_i8", "one_f32", "zero_i8",
    "one_f32", "center_u8",
]
first.output[0] = "diag_signed"
second.input[:] = [
    "diag_signed", "one_f32", "center_u8",
    "diag_stage2_signed_i8", "one_f32", "zero_i8",
    "one_f32", "center_u8",
]
threshold.input[1] = "center_u8"

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
