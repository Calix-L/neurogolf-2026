#!/usr/bin/env python3
"""Emit isolated TopK dtype trials from the current task173 baseline."""

from pathlib import Path

import onnx
from onnx import TensorProto

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

for label, dtype in (("i8", TensorProto.INT8), ("u8", TensorProto.UINT8),
                     ("i16", TensorProto.INT16), ("i32", TensorProto.INT32)):
    model = onnx.load(ROOT / "tmp_v123_final/task173.onnx")
    cast = next(node for node in model.graph.node if node.output == ["gs"])
    next(attr for attr in cast.attribute if attr.name == "to").i = dtype
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / f"task173_topk_{label}.onnx")
