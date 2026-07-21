#!/usr/bin/env python3
"""task174: ArgMax extrema, direct winner gathers, and int8 renderer."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task174_moment" / "task174_i8_moment.onnx"
HERE = Path(__file__).resolve().parent
TARGET = HERE / "task174_argmax_gather_i8.onnx"

m = onnx.load(SOURCE)
old = list(m.graph.node)
N = helper.make_node

# Prefix through row/column presence.  The old `colf` reshape served only the
# former winner-selection path and is now dead, so omit it explicitly.
nodes = old[:6] + old[7:12]

# ArgMax returns the first maximum by default and the last maximum when
# select_last_index=1.  Presence is binary, so these are the exact bbox ends.
nodes += [
    N("ArgMax", ["colpres"], ["left64"], name="left64", axis=2, keepdims=0,
      select_last_index=0),
    N("Cast", ["left64"], ["left8"], name="left8", to=TensorProto.UINT8),
    N("ArgMax", ["colpres"], ["right64"], name="right64", axis=2, keepdims=0,
      select_last_index=1),
    N("Cast", ["right64"], ["right8"], name="right8", to=TensorProto.UINT8),
    N("ArgMax", ["rowpres"], ["top64"], name="top64", axis=2, keepdims=0,
      select_last_index=0),
    N("Cast", ["top64"], ["top8"], name="top8", to=TensorProto.UINT8),
    N("ArgMax", ["rowpres"], ["bot64"], name="bot64", axis=2, keepdims=0,
      select_last_index=1),
    N("Cast", ["bot64"], ["bot8"], name="bot8", to=TensorProto.UINT8),
]

# Width/height and bbox centers fit exactly in uint8 (coordinates are 0..9).
nodes += [
    N("Sub", ["right8", "left8"], ["rl8"], name="rl8"),
    N("Add", ["rl8", "one_u8"], ["W8"], name="W8"),
    N("Sub", ["bot8", "top8"], ["bt8"], name="bt8"),
    N("Add", ["bt8", "one_u8"], ["H8"], name="H8"),
    N("Add", ["left8", "right8"], ["s08"], name="s08"),
    N("Cast", ["s08"], ["s8"], name="s8", to=TensorProto.INT8),
    N("Sub", ["twox_i8", "s8"], ["d8"], name="d8"),
    N("Reshape", ["d8", "sh31101"], ["d4"], name="d4"),
]

# Integer moments.  ORT 1.24 has no mixed
# uint8/int8 QLinearMatMul kernel, so retain MatMulInteger here.
nodes += [old[34]]

# A moment is zero iff its BOOL cast is false.  UINT8 ReduceMax implements an
# exact any-nonzero reduction for the bounded signed moments.
nodes += [
    N("Cast", ["mom"], ["mom_nz"], name="mom_nz", to=TensorProto.BOOL),
    N("Cast", ["mom_nz"], ["mom_nz8"], name="mom_nz8", to=TensorProto.UINT8),
    N("ReduceMax", ["mom_nz8"], ["any_nz"], name="any_nz", axes=[2, 3], keepdims=0),
    N("Equal", ["any_nz", "zero_u8"], ["pick"], name="pick"),
    N("Cast", ["pick"], ["pick8"], name="pick8", to=TensorProto.UINT8),
    N("ArgMax", ["pick8"], ["winner1"], name="winner1", axis=0, keepdims=0),
    N("Squeeze", ["winner1", "ax0"], ["winner"], name="winner"),
    # Scalar bbox fields and the selected colour are gathered directly.
    N("Gather", ["top8", "winner"], ["top_b8"], name="top_b8", axis=0),
    N("Cast", ["top_b8"], ["top_b"], name="top_b", to=TensorProto.INT32),
    N("Gather", ["left8", "winner"], ["left_b8"], name="left_b8", axis=0),
    N("Cast", ["left_b8"], ["left_b"], name="left_b", to=TensorProto.INT32),
    N("Gather", ["H8", "winner"], ["Hb8"], name="Hb8", axis=0),
    N("Cast", ["Hb8"], ["Hb"], name="Hb", to=TensorProto.INT32),
    N("Gather", ["W8", "winner"], ["Wb8"], name="Wb8", axis=0),
    N("Cast", ["Wb8"], ["Wb"], name="Wb", to=TensorProto.INT32),
    N("Gather", ["col_i", "winner"], ["kcol64"], name="kcol64", axis=1),
    N("Cast", ["kcol64"], ["kcolf"], name="kcolf", to=TensorProto.FLOAT16),
    # Keep winner1 rank-one so the selected mask retains NCHW rank four.
    N("Gather", ["P3b", "winner1"], ["box0m"], name="box0m", axis=0),
]

# Existing fixed 5x5 crop and bbox mask.
nodes += old[52:61]

# ORT 1.24 has no int8 Where kernel, so retain the compact fp16 renderer.
nodes += [
    N("Where", ["patt", "kcolf", "_finite_gate_zero_f16"], ["pkg"], name="pkg"),
    N("Where", ["Bb", "pkg", "neg1_f"], ["vg"], name="vg"),
    N("Equal", ["chid4", "vg"], ["out5r"], name="out5r"),
    old[64],
]

del m.graph.node[:]
m.graph.node.extend(nodes)

# Replace fp16 renderer constants and add the Squeeze axis.
drop = {"coord_u8", "ten_u8", "zero_u8", "boolcast_zero_f32"}
kept = [x for x in m.graph.initializer if x.name not in drop]
kept += [
    numpy_helper.from_array(np.asarray(0, dtype=np.uint8), "zero_u8"),
    numpy_helper.from_array(np.asarray(1, dtype=np.uint8), "one_u8"),
    numpy_helper.from_array(np.asarray([0], dtype=np.int64), "ax0"),
]
del m.graph.initializer[:]
m.graph.initializer.extend(kept)

used = {x for n in m.graph.node for x in n.input if x}
for x in list(m.graph.initializer):
    if x.name not in used:
        m.graph.initializer.remove(x)
del m.graph.value_info[:]

onnx.checker.check_model(m, full_check=True)
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
TARGET.parent.mkdir(parents=True, exist_ok=True)
onnx.save(m, TARGET)
print(TARGET)
