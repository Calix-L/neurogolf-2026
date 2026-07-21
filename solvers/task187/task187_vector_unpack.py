#!/usr/bin/env python3
"""Replace task187's serial byte-bit extraction with three broadcast lanes."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name("task187_vector_unpack.onnx")
m = onnx.load(ROOT / "tmp_v147_task379" / "task187.onnx")

# Nodes 76..118 are three serial uint8 unpack chains and their Concat.
prefix = list(m.graph.node[:76])
suffix = list(m.graph.node[119:])
nodes = prefix
parts = []
for lane, src in enumerate(("safe_name_104", "safe_name_105", "safe_name_106")):
    shifted = f"vu_shift_{lane}"
    bits = f"vu_bits_{lane}"
    nodes.append(helper.make_node(
        "BitShift", [src, "vu_shifts"], [shifted], name=shifted, direction="RIGHT"
    ))
    nodes.append(helper.make_node(
        "BitwiseAnd", [shifted, "one_bit_u8"], [bits], name=bits
    ))
    parts.append(bits)

# Column 24 is the least significant bit of the fourth byte.
last = "vu_last"
nodes.append(helper.make_node(
    "BitwiseAnd", ["safe_name_107", "one_bit_u8"], [last], name=last
))
parts.append(last)
nodes.append(helper.make_node("Concat", parts, ["safe_name_117"], name="safe_name_117", axis=3))
nodes.extend(suffix)
del m.graph.node[:]
m.graph.node.extend(nodes)
m.graph.initializer.append(numpy_helper.from_array(
    np.arange(8, dtype=np.uint8).reshape(1, 1, 1, 8), "vu_shifts"
))
del m.graph.value_info[:]
onnx.checker.check_model(m, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(m, OUT)
print(OUT)
