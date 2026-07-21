#!/usr/bin/env python3
"""task092: select the five active colors once, then render both directions."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v149_crossrule" / "task092.onnx"
# The accepted artifact is frozen. Further executions write an experiment file
# so staging cannot accidentally be changed underneath its attestation.
OUT = Path(__file__).with_name("task092_active5_direct_experiment.onnx")
base = onnx.load(SRC)
imap = {x.name: x for x in base.graph.initializer}


def clone(x):
    return type(x).FromString(x.SerializeToString())


inits = [clone(x) for x in base.graph.initializer]
inits.append(numpy_helper.from_array(
    np.array([0, 1, 1, 1, 1, 1, 1, 1, 1, 1], np.float32), "nonzero_colors"
))
nodes = []


def n(op, inputs, out, **attrs):
    outputs = out if isinstance(out, list) else [out]
    nodes.append(helper.make_node(op, inputs, outputs, name=outputs[0], **attrs))
    return outputs if len(outputs) > 1 else outputs[0]


# Compact valid-domain label canvas: zero in-grid and sentinel 10 outside.
row_any = n("ReduceMax", ["input"], "row_any", axes=[1, 3], keepdims=1)
col_any = n("ReduceMax", ["input"], "col_any", axes=[1, 2], keepdims=1)
row_ok = n("Cast", [row_any], "row_ok", to=TensorProto.BOOL)
col_ok = n("Cast", [col_any], "col_ok", to=TensorProto.BOOL)
col_canvas = n("Where", [col_ok, "safe_name_0", "safe_name_1"], "col_canvas")
canvas = n("Where", [row_ok, col_canvas, "safe_name_1"], "canvas")

# Every generated task has exactly five nonzero colors and two endpoints per
# color. Select these colors once; both directional renderers share the lanes.
counts = n("Einsum", ["input", "nonzero_colors"], "counts", equation="bchw,c->bc")
_, colors_i64 = n("TopK", [counts, "safe_name_5"], ["active_values", "colors_i64"],
                  axis=1, largest=1, sorted=0)
color = n("Cast", [colors_i64], "color", to=TensorProto.UINT8)

# Coordinate first and second moments. The two roots are recovered exactly by
# min/max = (sum +/- sqrt(2*sumsq-sum^2))/2.
projections = []
for tag, weight, equation in (
    ("cs", "safe_name_11", "bchw,w->bc"),
    ("rs", "safe_name_11", "bchw,h->bc"),
    ("cq", "safe_name_12", "bchw,w->bc"),
    ("rq", "safe_name_12", "bchw,h->bc"),
):
    full = n("Einsum", ["input", weight], f"{tag}_full", equation=equation)
    selected = n("GatherElements", [full, colors_i64], f"{tag}_selected", axis=1)
    projections.append(n("Cast", [selected], tag, to=TensorProto.FLOAT16))
cs, rs, cq, rq = projections


def roots(prefix, total, squares):
    twice_q = n("Add", [squares, squares], f"{prefix}_twice_q")
    sum_sq = n("Mul", [total, total], f"{prefix}_sum_sq")
    disc = n("Sub", [twice_q, sum_sq], f"{prefix}_disc")
    distance = n("Sqrt", [disc], f"{prefix}_distance")
    low_twice = n("Sub", [total, distance], f"{prefix}_low_twice")
    low = n("Mul", [low_twice, "safe_name_4"], f"{prefix}_low")
    high = n("Sub", [total, low], f"{prefix}_high")
    return low, high, distance


c_low_f, c_high_f, c_distance = roots("c", cs, cq)
r_low_f, r_high_f, r_distance = roots("r", rs, rq)
c_low = n("Cast", [c_low_f], "c_low_u8", to=TensorProto.UINT8)
c_high = n("Cast", [c_high_f], "c_high_u8", to=TensorProto.UINT8)
r_low = n("Cast", [r_low_f], "r_low_u8", to=TensorProto.UINT8)
r_high = n("Cast", [r_high_f], "r_high_u8", to=TensorProto.UINT8)
# Horizontal sticks become five complete ScatterND row updates.
hu = "v134_axes_092_0"  # axes [1,3] -> [1,1,5,1]
hleft = n("Unsqueeze", [c_low, hu], "hleft")
hright = n("Unsqueeze", [c_high, hu], "hright")
hcolor = n("Unsqueeze", [color, hu], "hcolor")
hrow = n("Unsqueeze", [r_low, hu], "hrow")
hlen = n("Sub", [hright, hleft], "hlen")
hdelta = n("Sub", ["safe_name_13", hleft], "hdelta")
hmask = n("LessOrEqual", [hdelta, hlen], "hmask")
hupdates = n("Where", [hmask, hcolor, "safe_name_0"], "hupdates")
hrow64 = n("Cast", [hrow], "hrow64", to=TensorProto.INT64)
hindices = n("Pad", [hrow64, "h_index_pads"], "hindices", mode="constant")
hcanvas = n("ScatterND", [canvas, hindices, hupdates], "hcanvas", reduction="max")

# Vertical colors use their own min-column. Horizontal endpoint columns are
# guaranteed not to be vertical corridors, so invalid horizontal lanes cannot
# collide with any valid vertical lane and no TopK reversal/restaging is needed.
vu = "v134_axes_092_1"  # axes [1,2] -> [1,1,1,5]
vtop = n("Unsqueeze", [r_low, vu], "vtop")
vbottom = n("Unsqueeze", [r_high, vu], "vbottom")
vcolor = n("Unsqueeze", [color, vu], "vcolor")
vlen = n("Sub", [vbottom, vtop], "vlen")
vdelta = n("Sub", ["safe_name_14", vtop], "vdelta")
vmask = n("LessOrEqual", [vdelta, vlen], "vmask")
vcol32 = n("Cast", [c_low], "vcol32", to=TensorProto.INT32)
vcol4 = n("Unsqueeze", [vcol32, vu], "vcol4")
vindices = n("Expand", [vcol4, "safe_name_9"], "vindices")
old_values = n("GatherElements", [hcanvas, vindices], "old_values", axis=3)
vupdates = n("Where", [vmask, vcolor, old_values], "vupdates")
label = n("ScatterElements", [hcanvas, vindices, vupdates], "label", axis=3)
n("Equal", [label, "safe_name_15"], "output")

used = {x for node in nodes for x in node.input}
inits = [x for x in inits if x.name in used]
graph = helper.make_graph(
    nodes, "task092_active5_direct",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
    inits,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=8)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
