#!/usr/bin/env python3
"""Make the truth-safe lucifer task370 QLinearConv solver statically scorable."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "bundles/lucifer_compress/extracted/task370.onnx"
OUTPUT = Path(__file__).with_name("task370_qconv_scorable.onnx")

model = onnx.load(SOURCE)
shapes = {
    "crop5f": (TensorProto.FLOAT, [1, 1, 5, 5]),
    "crop5u": (TensorProto.UINT8, [1, 1, 5, 5]),
    "crop_r": (TensorProto.UINT8, [1, 1, 5, 5]),
    "crop_c": (TensorProto.UINT8, [1, 1, 5, 5]),
    "Bc": (TensorProto.UINT8, [1, 1, 20, 20]),
    "Tc": (TensorProto.UINT8, [1, 1, 20, 20]),
    "tcr": (TensorProto.UINT8, [1, 1, 20, 20]),
    "T": (TensorProto.UINT8, [1, 1, 20, 20]),
    "T_b": (TensorProto.BOOL, [1, 1, 20, 20]),
    "m1b": (TensorProto.BOOL, [1, 1, 20, 20]),
    "mask20": (TensorProto.BOOL, [1, 1, 20, 20]),
    "mask30": (TensorProto.BOOL, [1, 1, 30, 30]),
}
keep = [value for value in model.graph.value_info if value.name not in shapes]
del model.graph.value_info[:]
model.graph.value_info.extend(keep)
for name, (dtype, shape) in shapes.items():
    model.graph.value_info.append(helper.make_tensor_value_info(name, dtype, shape))

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
