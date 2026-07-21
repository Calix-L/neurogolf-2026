#!/usr/bin/env python3
"""Broadcast task017's identical left comparison indices across periods."""

from pathlib import Path

import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task017_compact_mod_classifier.onnx"
OUTPUT = HERE / "task017_compact_mod_broadcast.onnx"


def build() -> onnx.ModelProto:
    model = onnx.load(SOURCE)
    item = next(value for value in model.graph.initializer if value.name == "pair_left")
    values = numpy_helper.to_array(item)
    if values.shape != (6, 20) or not (values == values[0]).all():
        raise RuntimeError("pair_left is not six identical index rows")
    item.CopyFrom(numpy_helper.from_array(values[0].copy(), "pair_left"))
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
