#!/usr/bin/env python3
"""Keep task017's 0..9 probe-match scores in uint8."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(exist_ok=True)
OUT = OUTDIR / "task017_qlinear_score.onnx"
model = onnx.load(ROOT / "tmp_v94" / "task017.onnx")
node = next(x for x in model.graph.node if x.output == ["scores_i32"])
assert node.op_type == "MatMulInteger"
node.op_type = "QLinearMatMul"
node.input[:] = [
    "matches_u8", "unit_scale", "zero_u8",
    "ones9", "unit_scale", "zero_u8",
    "unit_scale", "zero_u8",
]
model.graph.initializer.extend([
    numpy_helper.from_array(np.array(1, np.float32), "unit_scale"),
    numpy_helper.from_array(np.array(0, np.uint8), "zero_u8"),
])
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
