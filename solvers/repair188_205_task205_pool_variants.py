#!/usr/bin/env python3
"""Build compact task205 variants with shorter locator pooling windows."""
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_second_repairs/score_task205_orig/task205.onnx"
OUT = Path(__file__).resolve().parent

for kernel in range(6, 11):
    model = onnx.load(SOURCE)
    for node in model.graph.node:
        if node.op_type == "AveragePool":
            next(a for a in node.attribute if a.name == "kernel_shape").ints[:] = [kernel]
    onnx.save(model, OUT / f"task205_pool{kernel}.onnx")
