#!/usr/bin/env python3
"""Encode task182's dynamic correlation kernel directly as signed +/-1."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v175_fastbatch" / "task182.onnx"
OUTPUT = Path(__file__).resolve().parent / "task182_signed_kernel.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "tmask_u8":
        continue
    if output == "kern":
        node = onnx.helper.make_node(
            "Where", ["tmask_b", "one_i8", "neg_one_i8"], ["kern"]
        )
    elif output == "thr_f16":
        continue
    elif output == "thr_u8":
        node.input[0] = "nshape_f16"
    elif output == "score":
        # Signed kernel values already represent (2*mask - 1).
        node.input[5] = "zero_i8"
        node.input[7] = "z_u8"
    nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)

remove = {"yzp", "yzp_f16"}
initializers = [item for item in model.graph.initializer if item.name not in remove]
initializers.extend(
    [
        numpy_helper.from_array(np.array(1, dtype=np.int8), "one_i8"),
        numpy_helper.from_array(np.array(-1, dtype=np.int8), "neg_one_i8"),
        numpy_helper.from_array(np.array(0, dtype=np.int8), "zero_i8"),
    ]
)
del model.graph.initializer[:]
model.graph.initializer.extend(initializers)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
