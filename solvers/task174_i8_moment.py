#!/usr/bin/env python3
"""task174: exact width<=5 mirror test via signed first row moments."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v295_safe280" / "task174.onnx"
OUTPUT = Path(__file__).with_name("task174_i8_moment.onnx")


def cast(name, src, dst, dtype):
    return helper.make_node("Cast", [src], [dst], to=dtype, name=name)


model = onnx.load(SOURCE)
old = list(model.graph.node)
nodes = []

# Prefix through the candidate masks.  Binary geometry is exact in uint8 and
# costs half as much as the former fp16 tensor.
for node in old[:10]:
    if node.output and node.output[0] == "M16":
        next(a for a in node.attribute if a.name == "to").i = TensorProto.UINT8
    nodes.append(node)

# Row/column occupancy remains uint8.  Obtain extrema directly instead of
# multiplying by forward and reverse fp16 coordinate ramps.
nodes.extend(old[10:12])
nodes.extend([
    cast("cb", "colpres", "cb", TensorProto.BOOL),
    helper.make_node("Where", ["cb", "coord_u8", "ten_u8"], ["cminv"]),
    helper.make_node("ReduceMin", ["cminv"], ["cmin8"], axes=[2], keepdims=0),
    helper.make_node("Where", ["cb", "coord_u8", "zero_u8"], ["cmaxv"]),
    helper.make_node("ReduceMax", ["cmaxv"], ["cmax8"], axes=[2], keepdims=0),
    cast("left", "cmin8", "left", TensorProto.INT32),
    cast("right", "cmax8", "right", TensorProto.INT32),
    cast("rb", "rowpres", "rb", TensorProto.BOOL),
    helper.make_node("Where", ["rb", "coord_u8", "ten_u8"], ["rminv"]),
    helper.make_node("ReduceMin", ["rminv"], ["rmin8"], axes=[2], keepdims=0),
    helper.make_node("Where", ["rb", "coord_u8", "zero_u8"], ["rmaxv"]),
    helper.make_node("ReduceMax", ["rmaxv"], ["rmax8"], axes=[2], keepdims=0),
    cast("top", "rmin8", "top", TensorProto.INT32),
    cast("bot", "rmax8", "bot", TensorProto.INT32),
])

# Preserve width/height calculation (old nodes 26..29).
nodes.extend(old[26:30])

# For a row whose occupied columns lie in an interval of width at most five,
# sum(2*x-(left+right)) == 0 iff that row is mirror symmetric.  All generated
# objects have width 2..5.  MatMulInteger evaluates the ten row moments in one
# exact batched contraction without constructing the former 3x10x10 reflector.
nodes.extend([
    helper.make_node("Add", ["left", "right"], ["s0"]),
    cast("s8", "s0", "s8", TensorProto.INT8),
    helper.make_node("Sub", ["twox_i8", "s8"], ["d8"]),
    helper.make_node("Reshape", ["d8", "sh31101"], ["d4"]),
    helper.make_node("MatMulInteger", ["M16", "d4"], ["mom"]),
    helper.make_node("Abs", ["mom"], ["amom"]),
    helper.make_node("ReduceMax", ["amom"], ["energy"], axes=[2, 3], keepdims=0),
    helper.make_node("Equal", ["energy", "c0_32"], ["pick"]),
])

# Everything after the old symmetry predicate is unchanged.
nodes.extend(old[37:])
del model.graph.node[:]
model.graph.node.extend(nodes)

drop = {"xidxf", "xrevf", "xygrid", "axes23"}
kept = [x for x in model.graph.initializer if x.name not in drop]
kept.extend([
    numpy_helper.from_array(np.arange(10, dtype=np.uint8), "coord_u8"),
    numpy_helper.from_array(np.asarray(10, dtype=np.uint8), "ten_u8"),
    numpy_helper.from_array(np.asarray(0, dtype=np.uint8), "zero_u8"),
    numpy_helper.from_array((2 * np.arange(10)).astype(np.int8)[None, :], "twox_i8"),
    numpy_helper.from_array(np.asarray([3, 1, 10, 1], dtype=np.int64), "sh31101"),
])
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

# Prune any constants made dead by the replacement.
used = {name for node in model.graph.node for name in node.input}
kept = [x for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]

onnx.checker.check_model(model, full_check=True)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
