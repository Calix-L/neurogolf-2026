#!/usr/bin/env python3
"""Build task379 with one canonical horizontal solver for both orientations."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


OUT = Path(__file__).with_name("task379.onnx")


def init(name, value, dtype=None):
    a = np.asarray(value, dtype=dtype)
    return numpy_helper.from_array(a, name=name)


nodes = []


def n(op, inputs, output, **attrs):
    nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
    return output


# Coordinate/projection constants. Values are one-based so zero means absent.
inits = [
    init("ri", np.arange(1, 21).reshape(1, 1, 20, 1), np.uint8),
    init("ci", np.arange(1, 21).reshape(1, 1, 1, 20), np.uint8),
    init("idx", np.arange(1, 31), np.float32),
    init("sel2", np.eye(10, dtype=np.float32)[2]),
    init("sel8", np.eye(10, dtype=np.float32)[8]),
    init("big", 200, np.uint8),
    init("u0", 0, np.uint8),
    init("u1", 1, np.uint8),
    init("u2", 2, np.uint8),
    init("s0", [0], np.int64),
    init("i0", 0, np.int64),
    init("e20", [20], np.int64),
    init("colors", np.array([1, 3, 0, 4, 5, 6, 7, 9, 2, 10], np.uint8).reshape(1, 10, 1, 1)),
    init("padsx", [0, 0, 10, 10], np.int64),
    init("pad_axes", [2, 3], np.int64),
]

# Both directional projections are cheap; all expensive path/rendering logic is
# performed once after selecting the canonical (horizontal-line) orientation.
cs = n("Einsum", ["input", "sel8", "idx"], "cs", equation="abcd,b,c->ad")
rs = n("Einsum", ["input", "sel8", "idx"], "rs", equation="abcd,b,d->ac")
mc30f = n("Einsum", ["input", "sel2", "idx"], "mc30f", equation="abcd,b,d->c")
mr30f = n("Einsum", ["input", "sel2", "idx"], "mr30f", equation="abcd,b,c->d")
mc30 = n("Cast", [mc30f], "mc30", to=TensorProto.UINT8)
mr30 = n("Cast", [mr30f], "mr30", to=TensorProto.UINT8)
mc = n("Slice", [mc30, "s0", "e20"], "mc")
mr = n("Slice", [mr30, "s0", "e20"], "mr")

# A transposed problem has a cyan vertical line, hence cyan is present in row 0.
# rs[:,0] is zero for the native horizontal orientation and non-zero otherwise.
first = n("Gather", [rs, "i0"], "first", axis=1)
xpose = n("Cast", [first], "xpose", to=TensorProto.BOOL)
line_score = n("Where", [xpose, cs, rs], "line_score")
marker = n("Where", [xpose, mc, mr], "marker")

# Locate first/last guide line in canonical row coordinates.
lmini = n("ArgMax", [line_score], "lmini", axis=1, keepdims=1, select_last_index=0)
lmin = n("Cast", [lmini], "lmin", to=TensorProto.UINT8)
lmin1 = n("Add", [lmin, "u1"], "lmin1")
lmaxi = n("ArgMax", [line_score], "lmaxi", axis=1, keepdims=1, select_last_index=1)
lmax = n("Cast", [lmaxi], "lmax", to=TensorProto.UINT8)
lmax1 = n("Add", [lmax, "u1"], "lmax1")

# Each red marker draws toward the nearest externally visible guide, or toward
# both guides when it lies between them. Unsigned wraparound makes the interval
# test especially compact.
top = n("Less", [marker, lmin1], "top")
low0 = n("Where", [top, marker, lmin1], "low0")
bottom = n("Greater", [marker, lmax1], "bottom")
low = n("Where", [bottom, lmax1, low0], "low")
active_line = n("Cast", [lmin], "active_line", to=TensorProto.BOOL)
active_marker = n("Cast", [marker], "active_marker", to=TensorProto.BOOL)
active = n("And", [active_marker, active_line], "active")
low_active = n("Where", [active, low, "big"], "low_active")
diff = n("Sub", ["ri", low_active], "diff")
high0 = n("Where", [top, lmin1, lmax1], "high0")
high = n("Where", [bottom, marker, high0], "high")
span = n("Sub", [high, low], "span")
path = n("LessOrEqual", [diff, span], "path")
lab_path = n("Where", [path, "u0", "u1"], "lab_path")

# Render the cyan guide rows in canonical orientation.
lmaxa = n("Where", [active_line, lmax1, "big"], "lmaxa")
eq_max = n("Equal", ["ri", lmaxa], "eq_max")
lmina = n("Where", [active_line, lmin1, "big"], "lmina")
eq_min = n("Equal", ["ri", lmina], "eq_min")
line = n("Or", [eq_min, eq_max], "line")
line2 = n("Where", [line, "u2", "u0"], "line2")
lab_guide = n("Max", [lab_path, line2], "lab_guide")
cent8 = n("Where", [path, lab_guide, "u0"], "cent8")
gate8 = n("MaxPool", [cent8], "gate8", kernel_shape=[3, 3], pads=[1, 1, 1, 1])

# Recover original dimensions and swap them for canonical rendering when needed.
grid_rs = n("Einsum", ["input"], "grid_rs", equation="abcd->c")
width_f = n("ReduceMax", [grid_rs, "s0"], "width_f", keepdims=1)
width = n("Cast", [width_f], "width", to=TensorProto.UINT8)
hmaxi = n("ArgMax", [grid_rs], "hmaxi", axis=0, keepdims=1, select_last_index=1)
hmax = n("Cast", [hmaxi], "hmax", to=TensorProto.UINT8)
height = n("Add", [hmax, "u1"], "height")
canon_h = n("Where", [xpose, width, height], "canon_h")
canon_w = n("Where", [xpose, height, width], "canon_w")
in_r = n("LessOrEqual", ["ri", canon_h], "in_r")
r_mask = n("Where", [in_r, "u0", "big"], "r_mask")
in_c = n("LessOrEqual", ["ci", canon_w], "in_c")
c_mask = n("Where", [in_c, "u0", "big"], "c_mask")
lab_gate = n("Max", [gate8, lab_guide, r_mask, c_mask], "lab_gate")
lab_canonical = n("Sub", [lab_gate, cent8], "lab_canonical")

# Map the canonical 20x20 answer back to the input orientation.
lab_transposed = n("Transpose", [lab_canonical], "lab_transposed", perm=[0, 1, 3, 2])
lab_raw = n("Where", [xpose, lab_transposed, lab_canonical], "lab_raw")
lab30 = n("Pad", [lab_raw, "padsx", "big", "pad_axes"], "lab30", mode="constant")
n("Equal", [lab30, "colors"], "output")

graph = helper.make_graph(
    nodes,
    "task379_canonical",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
    initializer=inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
