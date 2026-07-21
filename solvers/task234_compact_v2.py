#!/usr/bin/env python3
"""Compact task234 colours and make each axis' interval self-selecting."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task234_closedform.onnx"
OUT = HERE / "task234_compact_v2.onnx"

m = onnx.load(SRC)
g = m.graph

# Background is guaranteed present (the generator leaves a one-cell margin).
g.initializer.extend([
    numpy_helper.from_array(
        np.asarray([[True] + [False] * 9], dtype=np.bool_), name="bg_bool"
    )
])

rebuilt = []
for n in list(g.node):
    out = n.output[0] if n.output else ""

    # Work out the frog colour in BOOL.  This removes two 10-way FLOAT
    # intermediates: present_nonbackground - tongue.
    if out == "mul_4":
        continue
    if out == "tongue_onehot":
        rebuilt.append(n)
        rebuilt.extend([
            helper.make_node("Xor", ["greater_2", "bg_bool"], ["present_nb_bool"]),
            helper.make_node("Xor", ["present_nb_bool", "tongue_onehot"], ["frog_bool"]),
        ])
        continue
    if out == "sub_17":
        continue
    if out == "cast_18":
        n.input[0] = "frog_bool"

    if out == "tongue_den_r":
        rebuilt.append(n)
        rebuilt.append(
            helper.make_node("Greater", ["tongue_den_r", "ZEROf"], ["greater_87"])
        )
        continue

    # Presence of singleton nonbackground rows is exactly the orientation bit.
    # Reuse the already computed denominator instead of reducing cast_8 again.
    if out == "reducesum_86":
        continue
    if out == "greater_87":
        continue

    # The >=2 masks are precisely the fly body's interval on either axis.  An
    # axis with singleton lines needs the moved interval; the other axis keeps
    # the original body interval.  Selecting the scalar start makes the final
    # 30-way vector mux unnecessary.
    if out in {"greater_32", "greater_34"}:
        continue
    if out == "greaterorequal_61":
        rebuilt.extend([
            helper.make_node(
                "Where", ["greater_87", "add_60", "cast_51"], ["row_start"]
            ),
            helper.make_node("GreaterOrEqual", ["idxf", "row_start"], ["greaterorequal_61"]),
        ])
        continue
    if out == "add_62":
        n.input[0] = "row_start"
    if out == "greaterorequal_81":
        rebuilt.extend([
            helper.make_node("Not", ["greater_87"], ["col_moves"]),
            helper.make_node(
                "Where", ["col_moves", "add_80", "cast_71"], ["col_start"]
            ),
            helper.make_node("GreaterOrEqual", ["idxf", "col_start"], ["greaterorequal_81"]),
        ])
        continue
    if out == "add_82":
        n.input[0] = "col_start"

    if out.startswith("where_88") or out.startswith("where_89"):
        continue
    if out == "concat_90_bool":
        n.input[:] = ["greater_25", "and_64", "greater_41"]
    if out == "concat_91_bool":
        n.input[:] = ["greater_28", "and_84", "greater_44"]

    rebuilt.append(n)

del g.node[:]
g.node.extend(rebuilt)

# Prune constants made dead by the BOOL colour rewrite.
used = {x for n in g.node for x in n.input}
for init in list(g.initializer):
    if init.name not in used:
        g.initializer.remove(init)
del g.value_info[:]
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
