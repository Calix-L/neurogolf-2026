#!/usr/bin/env python3
"""Probe whether five source-visible anchors uniquely select task076 orientation."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v307_safe009" / "task076.onnx"
OUTPUT = Path(__file__).with_name("task076_visible_k5.onnx")

def main():
    model = onnx.load(SOURCE)
    for item in model.graph.initializer:
        if item.name == "topk_visible":
            item.CopyFrom(numpy_helper.from_array(np.array([5], np.int64), item.name))
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)

if __name__ == "__main__": main()
