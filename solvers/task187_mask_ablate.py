#!/usr/bin/env python3
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
for mode in ("scalar", "first", "last"):
    model = onnx.load(ROOT / "tmp_v98" / "task187.onnx")
    for index, item in enumerate(model.graph.initializer):
        if item.name != "safe_name_6":
            continue
        if mode == "scalar":
            array = np.array(0xFF000001, np.uint32).reshape(1, 1, 1, 1)
        else:
            array = np.full((1, 1, 25, 1), 0xFF000001, np.uint32)
            array[:, :, 0 if mode == "first" else -1, :] = 0xFFFFFFFF
        model.graph.initializer[index].CopyFrom(numpy_helper.from_array(array, "safe_name_6"))
        break
    del model.graph.value_info[:]
    target = OUT / f"task187_mask_{mode}.onnx"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)
