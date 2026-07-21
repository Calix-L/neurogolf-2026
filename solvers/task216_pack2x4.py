#!/usr/bin/env python3
"""Pack task216 top-left corners into exact 2x4 UINT8 tiles."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v295_safe280" / "task216.onnx"
HERE = Path(__file__).resolve().parent
TARGET = HERE / "task216_pack2x4.onnx"

m = onnx.load(SOURCE)
old = list(m.graph.node)
N = helper.make_node
nodes = [deepcopy(x) for x in old[:3]]
nodes += [
    N("QLinearConv", ["cmap", "x_scale", "x_zp", "p24_w", "x_scale", "x_zp",
                       "x_scale", "x_zp"], ["p24_words"], name="p24_words",
      kernel_shape=[2, 4], strides=[2, 4], pads=[0, 0, 0, 0]),
    N("Flatten", ["p24_words"], ["p24_flat"], name="p24_flat"),
]

current = "p24_flat"
row_parts, col_parts = [], []
for i in range(4):
    idx64, byte = f"p24_idx64_{i}", f"p24_byte_{i}"
    bit64 = f"p24_bit64_{i}"
    idx, bit = f"p24_idx_{i}", f"p24_bit_{i}"
    tr, tc = f"p24_tr_{i}", f"p24_tc_{i}"
    rb, br = f"p24_rb_{i}", f"p24_br_{i}"
    cb, bc = f"p24_cb_{i}", f"p24_bc_{i}"
    row, col = f"p24_row_{i}", f"p24_col_{i}"
    nodes += [
        N("ArgMax", [current], [idx64], name=idx64, axis=1, keepdims=1),
        N("GatherElements", [current, idx64], [byte], name=byte, axis=1),
        N("GreaterOrEqual", [byte, "p24_powers"], [f"p24_ge_{i}"], name=f"p24_ge_{i}"),
        N("Where", [f"p24_ge_{i}", "p24_powers", "x_zp"], [f"p24_bits_{i}"],
          name=f"p24_bits_{i}"),
        N("ArgMax", [f"p24_bits_{i}"], [bit64], name=bit64, axis=1, keepdims=1),
        N("Cast", [idx64], [idx], name=idx, to=TensorProto.INT32),
        N("Cast", [bit64], [bit], name=bit, to=TensorProto.INT32),
        N("Div", [idx, "five_i32"], [tr], name=tr),
        N("Mod", [idx, "five_i32"], [tc], name=tc),
        N("Mul", [tr, "two_i32"], [rb], name=rb),
        N("Div", [bit, "four_i32"], [br], name=br),
        N("Add", [rb, br], [row], name=row),
        N("Mul", [tc, "four_i32"], [cb], name=cb),
        N("Mod", [bit, "four_i32"], [bc], name=bc),
        N("Add", [cb, bc], [col], name=col),
    ]
    row_parts.append(row)
    col_parts.append(col)
    if i != 3:
        nxt = f"p24_flat_{i+1}"
        nodes += [N("ScatterElements", [current, idx64, "zero11"], [nxt],
                    name=nxt, axis=1)]
        current = nxt

nodes += [
    N("Concat", row_parts, ["rows14"], name="rows14", axis=1),
    N("Concat", col_parts, ["cols14"], name="cols14", axis=1),
    N("Squeeze", ["rows14"], ["rows"], name="rows", axes=[0]),
    N("Squeeze", ["cols14"], ["cols"], name="cols", axes=[0]),
]
tail = next(i for i, n in enumerate(old) if "row_cands" in n.output)
nodes += [deepcopy(x) for x in old[tail:]]

del m.graph.node[:]
m.graph.node.extend(nodes)
m.graph.initializer.extend([
    numpy_helper.from_array(np.array([1, 2, 4, 8, 16, 32, 64, 128], np.uint8)
                            .reshape(1, 1, 2, 4), "p24_w"),
    numpy_helper.from_array(np.array([1, 2, 4, 8, 16, 32, 64, 128], np.uint8)
                            .reshape(1, 8), "p24_powers"),
    numpy_helper.from_array(np.array(2, np.int32), "two_i32"),
])
used = {x for n in nodes for x in n.input if x}
kept = [deepcopy(x) for x in m.graph.initializer if x.name in used]
del m.graph.initializer[:]
m.graph.initializer.extend(kept)
produced = {x for n in nodes for x in n.output if x}
kept_vi = [deepcopy(x) for x in m.graph.value_info if x.name in produced]
del m.graph.value_info[:]
m.graph.value_info.extend(kept_vi)
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
TARGET.parent.mkdir(parents=True, exist_ok=True)
onnx.save(m, TARGET)
print(TARGET)
