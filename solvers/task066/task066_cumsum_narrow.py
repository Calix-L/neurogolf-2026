#!/usr/bin/env python3
"""Probe bounded narrow integer CumSum for the two 20-element obstacle rows."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v173_followup" / "task066.onnx"

for dtype, tag in [(onnx.TensorProto.UINT8, "u8"),
                   (onnx.TensorProto.INT8, "i8")]:
    model = onnx.load(BASE)
    for node in model.graph.node:
        if node.output[0] in {"row2_i_39", "row3_i_40"}:
            next(attr for attr in node.attribute if attr.name == "to").i = dtype
    del model.graph.value_info[:]
    target = HERE / f"task066_cumsum_{tag}.onnx"
    try:
        model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
        onnx.checker.check_model(model, full_check=True)
        onnx.save(model, target)
        print(target)
    except Exception as error:
        print(tag, type(error).__name__, error)
