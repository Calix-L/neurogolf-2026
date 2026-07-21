#!/usr/bin/env python3
"""Replace task328's full inside mask with two broadcast OOB vectors."""

from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v282_exact_rolling" / "task328.onnx"
OUT = Path(__file__).with_name("task328_oob_vectors.onnx")

model = onnx.load(SRC)
old = list(model.graph.node)
assert old[61].output[0] == "rIn"
assert old[62].output[0] == "cIn"
assert old[63].output[0] == "inside"
assert old[64].output[0] == "label"

nodes = old[:63] + [
    helper.make_node("Where", ["rIn", "zero_u8", "ten_u8"],
                     ["r_oob"], name="r_oob"),
    helper.make_node("Where", ["cIn", "zero_u8", "ten_u8"],
                     ["c_oob"], name="c_oob"),
    helper.make_node("Max", ["coreLabel", "r_oob", "c_oob"],
                     ["label"], name="label"),
] + old[65:]
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
