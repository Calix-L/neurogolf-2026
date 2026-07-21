#!/usr/bin/env python3
"""Fuse task080 sampling with a bank for the only legal strides 3/4/5."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task080.onnx"
OUTPUT = HERE / "task080_dense_stride_bank.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "safe_name_32":
        next(a for a in node.attribute if a.name == "axes").ints[:] = [0, 1, 2, 3]
        next(a for a in node.attribute if a.name == "keepdims").i = 0
        nodes.append(node)
        continue
    if output == "safe_name_41":
        nodes.extend([
            helper.make_node("Sub", ["stride_scalar", "three_i32"], ["stride_index_i32"]),
            helper.make_node("Cast", ["stride_index_i32"], ["stride_index_i64"],
                             to=TensorProto.INT64),
            helper.make_node("OneHot", ["stride_index_i64", "depth3", "oh_values"],
                             ["stride_hot"], axis=-1),
            helper.make_node(
                "Einsum",
                ["input", "safe_name_0", "stride_selectors", "stride_selectors", "stride_hot"],
                ["sample_lab_f"],
                equation="nchw,kcxy,sih,sjw,as->nkij",
            ),
        ])
    elif output in {"safe_name_42", "sample_i64", "sample_f", "sample_lab_f",
                    "safe_name_90__narrow"}:
        continue
    elif output == "safe_name_40":
        nodes.append(helper.make_node("Squeeze", ["safe_name_38"], ["stride_scalar"],
                                      axes=[0, 1]))
        node.input[0] = "stride_scalar"
        nodes.append(node)
    elif output == "safe_name_82":
        node.input[:] = ["safe_name_21", "safe_name_40"]
        node.attribute.extend([helper.make_attribute("fmod", 1)])
        nodes.append(node)
        nodes.append(helper.make_node("Sub", ["safe_name_40", "one_f16"],
                                      ["stride_minus_one"]))
    elif output == "safe_name_83":
        node.input[1] = "stride_minus_one"
        nodes.append(node)
    elif output == "safe_name_90":
        node.input[0] = "safe_name_88"
        nodes.append(node)
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

remove = {"safe_name_7", "safe_name_8", "depth30", "safe_name_22", "safe_name_28"}
kept = [x for x in model.graph.initializer if x.name not in remove]
kept.extend([
    numpy_helper.from_array(np.asarray(3, dtype=np.int32), "three_i32"),
    numpy_helper.from_array(np.asarray(3, dtype=np.int64), "depth3"),
    numpy_helper.from_array(np.asarray(1, dtype=np.float16), "one_f16"),
])
for index, item in enumerate(kept):
    if item.name == "safe_name_21":
        kept[index] = numpy_helper.from_array(
            np.arange(30, dtype=np.float16), "safe_name_21"
        )
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

shape = [3, 10, 30]
dense = np.zeros(shape, dtype=np.float32)
for branch, stride in enumerate((3, 4, 5)):
    for index in range(10):
        column = min(index * stride, 29)
        dense[branch, index, column] = 1.0
model.graph.initializer.extend([
    numpy_helper.from_array(dense, "stride_selectors")
])
del model.graph.value_info[:]
onnx.save(model, HERE / "debug_precheck.onnx")
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
