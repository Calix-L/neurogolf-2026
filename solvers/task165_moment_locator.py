#!/usr/bin/env python3
"""Replace task165's spatial kite Conv with exact colour moments."""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task165_direct_locator_bitrows.onnx"
OUT = HERE / "task165_moment_locator.onnx"

m = onnx.load(SRC)
g = m.graph

# For the ten kite cells, the translation-invariant vertical variance numerator
# N*sum(r^2)-sum(r)^2 is exactly 81.  N=10 disambiguates sparse distractors.
r = np.arange(30, dtype=np.float32)
g.initializer.extend([
    numpy_helper.from_array(r, "moment_r"),
    numpy_helper.from_array(r * r, "moment_r2"),
    numpy_helper.from_array(r, "moment_c"),
    numpy_helper.from_array(np.asarray(10.0, np.float32), "moment_ten"),
    numpy_helper.from_array(np.asarray(81.0, np.float32), "moment_81"),
    numpy_helper.from_array(np.asarray(17.0, np.float32), "moment_17"),
    numpy_helper.from_array(np.asarray(0.1, np.float32), "moment_tenth"),
])

locator = [
    helper.make_node("Einsum", ["input"], ["colour_n"], equation="bcrq->bc"),
    helper.make_node("Einsum", ["input", "moment_r"], ["colour_sr"],
                     equation="bcrq,r->bc"),
    helper.make_node("Einsum", ["input", "moment_r2"], ["colour_sr2"],
                     equation="bcrq,r->bc"),
    helper.make_node("Einsum", ["input", "moment_c"], ["colour_sc"],
                     equation="bcrq,q->bc"),
    helper.make_node("Mul", ["colour_n", "colour_sr2"], ["row_m2a"]),
    helper.make_node("Mul", ["colour_sr", "colour_sr"], ["row_m2b"]),
    helper.make_node("Sub", ["row_m2a", "row_m2b"], ["row_var_num"]),
    helper.make_node("Equal", ["row_var_num", "moment_81"], ["row_var_is_81"]),
    helper.make_node("Equal", ["colour_n", "moment_ten"], ["colour_n_is_10"]),
    helper.make_node("And", ["row_var_is_81", "colour_n_is_10"], ["kite_colour"]),
    helper.make_node("Cast", ["kite_colour"], ["kite_colour_u8"], to=TensorProto.UINT8),
    helper.make_node("ArgMax", ["kite_colour_u8"], ["kite_idx"], axis=1, keepdims=1),
    helper.make_node("GatherElements", ["colour_sr", "kite_idx"], ["kite_sr"], axis=1),
    helper.make_node("GatherElements", ["colour_sc", "kite_idx"], ["kite_sc"], axis=1),
    helper.make_node("Sub", ["kite_sr", "moment_17"], ["kite_row10"]),
    helper.make_node("Mul", ["kite_row10", "moment_tenth"], ["kite_row_f32"]),
    helper.make_node("Cast", ["kite_row_f32"], ["rowk_f"], to=TensorProto.FLOAT16),
    helper.make_node("Mul", ["kite_sc", "moment_tenth"], ["kite_col_f32"]),
    helper.make_node("Cast", ["kite_col_f32"], ["kite_col_i32"], to=TensorProto.INT32),
    helper.make_node("Unsqueeze", ["kite_col_i32"], ["onehot_exact_0_squeezed"], axes=[2]),
]

# Replace Conv locator through its c0+5 chain.  The later row Cast is also
# redundant because the moment locator emits rowk_f directly.
nodes = locator + [n for n in list(g.node)[8:] if n.output != ["rowk_f"]]
del g.node[:]
g.node.extend(nodes)
used = {x for n in g.node for x in n.input}
for init in list(g.initializer):
    if init.name not in used:
        g.initializer.remove(init)
del g.value_info[:]
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
