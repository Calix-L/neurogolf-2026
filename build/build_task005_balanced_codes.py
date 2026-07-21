#!/usr/bin/env python3
"""Repair task005 locator by balancing color-code contributions."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "external" / "neurogolf7300" / "submission7300+" / "task005.onnx"
OUT_DIR = ROOT / "solvers_agent_task005_repair"
OUT = OUT_DIR / "task005.onnx"


def main():
    model = onnx.load(SOURCE)
    initializers = {x.name: x for x in model.graph.initializer}
    codes = np.arange(100, 110, dtype=np.uint8).reshape(1, 10, 1, 1)
    codes[0, 0, 0, 0] = 0
    color_w = codes.astype(np.float32)
    out_scale = np.asarray(4.0, dtype=np.float32)

    replacements = {
        "colors_u8": numpy_helper.from_array(codes, "colors_u8"),
        "color_w": numpy_helper.from_array(color_w, "color_w"),
    }
    kept = [replacements.get(x.name, x) for x in model.graph.initializer]
    kept.append(numpy_helper.from_array(out_scale, "locator_out_scale"))
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    qconv = model.graph.node[2]
    assert qconv.op_type == "QLinearConv"
    qconv.input[6] = "locator_out_scale"
    onnx.checker.check_model(model, full_check=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
