#!/usr/bin/env python3
"""Use the moment locator's colour counts directly for task165's fill colour."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task165_moment_bitrow_compact.onnx"
OUT = HERE / "task165_moment_direct_color.onnx"
m = onnx.load(SRC)
g = m.graph
g.initializer.append(numpy_helper.from_array(
    np.asarray([[True] + [False] * 9], np.bool_), "background_colour_bool"
))
g.initializer.append(numpy_helper.from_array(np.asarray(0.0, np.float32), "zero_f32"))

drop = {
    "seed_score", "scol", "srow_u8", "sr5u", "sr5", "sc5",
    "rows10", "cols10", "spatial_idx", "sparse10",
}
rebuilt = []
for n in g.node:
    out = n.output[0] if n.output else ""
    if out in drop:
        continue
    if out == "output":
        # Exactly two nonbackground colours are generated.  Removing the kite
        # colour and background from the present-colour mask gives the sparse
        # pixel/fill colour without locating a representative seed pixel.
        rebuilt.extend([
            helper.make_node("Greater", ["colour_n", "zero_f32"], ["present_colour"]),
            helper.make_node("Xor", ["present_colour", "kite_colour"], ["not_kite_colour"]),
            helper.make_node("Xor", ["not_kite_colour", "background_colour_bool"],
                             ["paint_colour"]),
            helper.make_node("Cast", ["paint_colour"], ["paint_colour_f32"],
                             to=TensorProto.FLOAT),
            helper.make_node("Unsqueeze", ["paint_colour_f32"], ["sparse10"],
                             axes=[2, 3]),
        ])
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
