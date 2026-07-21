#!/usr/bin/env python3
"""Test the analytically optimal q=1/46 scalar for zealous task100."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task100_q46.onnx"

model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+/task100.onnx")
p = next(x for x in model.graph.initializer if x.name == "p")
p.CopyFrom(numpy_helper.from_array(np.asarray([[1 / 46]], np.float32), name="p"))
onnx.save(model, OUT)
print(OUT)
