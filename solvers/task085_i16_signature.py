#!/usr/bin/env python3
"""Narrow task085's exact integer row signatures after their FLOAT Einsum."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v197_pool" / "task085.onnx"
TARGET = HERE / "task085_i16_signature.onnx"

model = onnx.load(SOURCE)
old = list(model.graph.node)
nodes = []
for node in old:
    copy = deepcopy(node)
    if copy.output and copy.output[0] == "sig_vec":
        copy.output[0] = "sig_vec_f"
        nodes.append(copy)
        nodes.append(helper.make_node(
            "Cast", ["sig_vec_f"], ["sig_vec"], to=TensorProto.INT16
        ))
        continue
    if copy.output and copy.output[0] in {"sig_padf", "sig_padb"}:
        continue
    if copy.output and copy.output[0] == "sig_prev":
        nodes.extend([
            helper.make_node(
                "Slice", ["sig_vec", "s0", "e29", "ax1"], ["sig_prev_head"]
            ),
            helper.make_node(
                "Concat", ["c_sent", "sig_prev_head"], ["sig_prev"], axis=1
            ),
        ])
        continue
    if copy.output and copy.output[0] == "sig_next":
        nodes.extend([
            helper.make_node(
                "Slice", ["sig_vec", "s1", "e30", "ax1"], ["sig_next_tail"]
            ),
            helper.make_node(
                "Concat", ["sig_next_tail", "c_sent"], ["sig_next"], axis=1
            ),
        ])
        continue
    if copy.op_type == "Greater" and copy.input and copy.input[0] == "sig_vec":
        copy.input[1] = "sig_zero_i16"
    nodes.append(copy)

sentinel = next(x for x in model.graph.initializer if x.name == "c_sent")
sentinel.CopyFrom(numpy_helper.from_array(np.asarray([[-30000]], np.int16), "c_sent"))
model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(0, np.int16), "sig_zero_i16"),
    numpy_helper.from_array(np.asarray([1], np.int64), "s1"),
    numpy_helper.from_array(np.asarray([29], np.int64), "e29"),
])

del model.graph.node[:]
model.graph.node.extend(nodes)
used = {name for node in nodes for name in node.input if name}
kept = [deepcopy(x) for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(parents=True, exist_ok=True)
onnx.save(model, TARGET)
print(TARGET)
