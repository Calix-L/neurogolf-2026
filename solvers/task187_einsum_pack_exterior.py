#!/usr/bin/env python3
"""Compact task187 input packing and render from the exterior mask directly."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).with_name("task187_einsum_pack_exterior.onnx")
m = onnx.load(ROOT / "tmp_v147_task379" / "task187.onnx")

# Emit two exact 15-bit lanes directly. Keeping each float sum at 15 bits is
# essential: one float32 25-bit bitset would lose low bits before the uint cast.
pack_nodes = [
    helper.make_node("Einsum", ["input", "pack_nonzero", "pack_low_weights"],
                     ["pack_low_f"], name="pack_low_f", equation="abcd,ebf,d->aecf"),
    helper.make_node("Cast", ["pack_low_f"], ["pack_low"], name="pack_low", to=onnx.TensorProto.UINT32),
    helper.make_node("Einsum", ["input", "pack_nonzero", "pack_high_weights"],
                     ["pack_high_f"], name="pack_high_f", equation="abcd,ebf,d->aecf"),
    helper.make_node("Cast", ["pack_high_f"], ["pack_high"], name="pack_high", to=onnx.TensorProto.UINT32),
    helper.make_node("BitShift", ["pack_high", "safe_name_1"], ["pack_high_shift"],
                     name="pack_high_shift", direction="LEFT"),
    helper.make_node("BitwiseOr", ["pack_low", "pack_high_shift"], ["pack_rows30"], name="pack_rows30"),
    helper.make_node("Slice", ["pack_rows30", "safe_name_24", "safe_name_29", "safe_name_26"],
                     ["safe_name_36"], name="safe_name_36"),
]

nodes = pack_nodes + list(m.graph.node[7:])

used = {name for node in nodes for name in node.input}
kept = [item for item in m.graph.initializer if item.name in used]
kept.extend([
    numpy_helper.from_array(
        np.array([[[0], [1], [1], [1], [1], [1], [1], [1], [1], [1]]], np.float32),
        "pack_nonzero",
    ),
    numpy_helper.from_array(
        np.array([2 ** d if d < 15 else 0 for d in range(30)], np.float32),
        "pack_low_weights",
    ),
    numpy_helper.from_array(
        np.array([2 ** (d - 15) if d >= 15 else 0 for d in range(30)], np.float32),
        "pack_high_weights",
    ),
])
del m.graph.node[:]
m.graph.node.extend(nodes)
del m.graph.initializer[:]
m.graph.initializer.extend(kept)
del m.graph.value_info[:]
onnx.checker.check_model(m, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(m, OUT)
print(OUT)
