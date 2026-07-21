#!/usr/bin/env python3
"""Use FP16 for task080's exact small-integer coordinate arithmetic."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task080_reuse_color_ramp.onnx"
BASE = ROOT / "tmp_v170_batch_safe" / "task080.onnx"
OUTPUT = Path(__file__).resolve().parent / "task080_fp16_coords.onnx"

model = onnx.load(SOURCE)
baseline = onnx.load(BASE)
base_init = {item.name: item for item in baseline.graph.initializer}

for node in model.graph.node:
    if node.output and node.output[0] == "sample_lab_f":
        del node.input[:]
        node.input.extend(["input", "safe_name_0", "sample_f", "sample_f"])
        next(a for a in node.attribute if a.name == "equation").s = b"nchw,kcxy,abih,dejw->nkij"
    elif node.output and node.output[0] == "safe_name_40":
        next(a for a in node.attribute if a.name == "to").i = TensorProto.FLOAT16

new_initializers = []
for item in model.graph.initializer:
    if item.name in {"safe_name_7", "safe_name_8"}:
        array = numpy_helper.to_array(item).astype(np.float16)
        new_initializers.append(numpy_helper.from_array(array, item.name))
    else:
        new_initializers.append(item)
new_initializers.append(base_init["safe_name_0"])
del model.graph.initializer[:]
model.graph.initializer.extend(new_initializers)

del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
