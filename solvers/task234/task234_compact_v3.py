#!/usr/bin/env python3
"""Narrow task234 interval state and replace arithmetic scalar muxes."""
from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task234_compact_v2.onnx"
OUT = HERE / "task234_compact_v3.onnx"

m = onnx.load(SRC)
g = m.graph
rebuilt = []

for n in list(g.node):
    out = n.output[0] if n.output else ""

    if out in {"greaterorequal_36", "greaterorequal_38"}:
        n.op_type = "Greater"
        n.input[1] = "ONEf"

    if out in {"cast_37", "cast_39"}:
        for a in n.attribute:
            if a.name == "to":
                a.i = TensorProto.UINT8

    # A contiguous body mask's size is last-first+1.  This keeps its 30-way
    # representation at one byte without widening it merely for ReduceSum.
    if out == "reducesum_52":
        rebuilt.extend([
            helper.make_node("ArgMax", ["cast_37"], ["row_body_last_i64"],
                             axis=1, keepdims=1, select_last_index=1),
            helper.make_node("Cast", ["row_body_last_i64"], ["row_body_last"],
                             to=TensorProto.FLOAT16),
            helper.make_node("Sub", ["row_body_last", "cast_51"], ["row_body_span"]),
            helper.make_node("Add", ["row_body_span", "ONEh"], ["reducesum_52"]),
        ])
        continue
    if out == "reducesum_72":
        rebuilt.extend([
            helper.make_node("ArgMax", ["cast_39"], ["col_body_last_i64"],
                             axis=1, keepdims=1, select_last_index=1),
            helper.make_node("Cast", ["col_body_last_i64"], ["col_body_last"],
                             to=TensorProto.FLOAT16),
            helper.make_node("Sub", ["col_body_last", "cast_71"], ["col_body_span"]),
            helper.make_node("Add", ["col_body_span", "ONEh"], ["reducesum_72"]),
        ])
        continue

    # Compare integer ArgMax coordinates directly.  ONNX Where supports FP16
    # scalars, avoiding the old cast-and-two-products implementation.
    if out == "greater_53":
        n.input[:] = ["argmax_50", "argmax_48"]
    if out == "greater_73":
        n.input[:] = ["argmax_70", "argmax_68"]
    if out in {"cast_54", "mul_57", "sub_58", "mul_59",
               "cast_74", "mul_77", "sub_78", "mul_79"}:
        continue
    if out == "add_60":
        rebuilt.append(helper.make_node(
            "Where", ["greater_53", "add_55", "sub_56"], ["add_60"]
        ))
        continue
    if out == "add_80":
        rebuilt.append(helper.make_node(
            "Where", ["greater_73", "add_75", "sub_76"], ["add_80"]
        ))
        continue

    rebuilt.append(n)

del g.node[:]
g.node.extend(rebuilt)
used = {x for n in g.node for x in n.input}
for init in list(g.initializer):
    if init.name not in used:
        g.initializer.remove(init)
del g.value_info[:]
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
