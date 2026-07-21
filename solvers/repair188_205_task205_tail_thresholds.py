#!/usr/bin/env python3
"""Scan the compact solver's 10x10 column boundary threshold."""
from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "orig": ROOT / "solvers_agent_second_repairs/score_task205_orig/task205.onnx",
    "boost": ROOT / "solvers_agent_second_repairs/task205_scan_t4.5.onnx",
}
OUT = Path(__file__).resolve().parent
for label, source in SOURCES.items():
    for threshold in (3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 6.5):
        model = onnx.load(source)
        init = next(x for x in model.graph.initializer if x.name == "thr")
        init.CopyFrom(numpy_helper.from_array(np.asarray(threshold, np.float32), name="thr"))
        onnx.save(model, OUT / f"task205_{label}_tail{threshold:.1f}.onnx")
