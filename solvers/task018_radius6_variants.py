#!/usr/bin/env python3
"""Restore task018 compact propagation's total radius without extra tensors."""
from pathlib import Path
import onnx

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "solvers_agent_task018_analytic" / "task018_compact_coord_i8.onnx"
OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)

for tag in ("seed9", "grow7", "seed9_grow7"):
    m = onnx.load(SRC)
    for node in m.graph.node:
        out = node.output[0] if node.output else ""
        if "seed9" in tag and out in {"seed1_rows", "seed2_rows", "seed1_cols", "seed2_cols"}:
            vertical = out.endswith("rows")
            shape = [9, 1] if vertical else [1, 9]
            pads = [4, 0, 4, 0] if vertical else [0, 4, 0, 4]
            for attr in node.attribute:
                if attr.name == "kernel_shape": attr.ints[:] = shape
                if attr.name == "pads": attr.ints[:] = pads
        if "grow7" in tag and out in {"safe_name_118", "safe_name_433"}:
            for attr in node.attribute:
                if attr.name == "kernel_shape": attr.ints[:] = [7, 7]
                if attr.name == "pads": attr.ints[:] = [3, 3, 3, 3]
    # Output extents are unchanged by same-padding pools; preserve the source's
    # manually proven shapes because dynamic Slice/Pad inference cannot recover
    # all of them from scratch.
    onnx.checker.check_model(m, full_check=True)
    path = OUT / f"task018_{tag}.onnx"
    onnx.save(m, path)
    print(path)
