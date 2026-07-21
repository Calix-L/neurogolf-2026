#!/usr/bin/env python3
"""Replace task133's four seed+conv branches by four direct sprite pads."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v157_task018_task286_truth/task133.onnx"
OUT = Path(__file__).resolve().parent / "task133_top4_pad_renderer.onnx"


def init(name, a):
    return numpy_helper.from_array(np.asarray(a), name=name)


m = onnx.load(SRC)
nodes = list(m.graph.node[:130])  # through k4; replace original render tail
# Reverse the canonical 3x3 pattern once. Resize commutes with this reversal,
# so all four directly padded sprites match Conv's cross-correlation placement.
for node in nodes:
    if node.op_type == "Resize" and node.input[0] == "pat":
        node.input[0] = "pat_flip"
first_resize = next(i for i, node in enumerate(nodes) if node.op_type == "Resize")
nodes.insert(first_resize, helper.make_node(
    "Slice", ["pat", "rev_starts", "rev_ends", "rev_axes", "rev_steps"],
    ["pat_flip"]))
inits = list(m.graph.initializer)
inits += [
    init("pad_pat12", np.array([0, 0, 0, 0, 0, 0, 9, 9], np.int64)),
    init("pad_k2_12", np.array([0, 0, 0, 0, 0, 0, 6, 6], np.int64)),
    init("pad_k3_12", np.array([0, 0, 0, 0, 0, 0, 3, 3], np.int64)),
    init("topk4", np.array([4], np.int64)),
    init("one_i64", np.array(1, np.int64)),
    init("eighteen_i64", np.array(18, np.int64)),
    init("zeros2_i64", np.zeros(2, np.int64)),
    init("rev_starts", np.array([-1, -1], np.int64)),
    init("rev_ends", np.array([np.iinfo(np.int64).min, np.iinfo(np.int64).min], np.int64)),
    init("rev_axes", np.array([2, 3], np.int64)),
    init("rev_steps", np.array([-1, -1], np.int64)),
]
nodes += [
    helper.make_node("Pad", ["pat_flip", "pad_pat12"], ["pat12"]),
    helper.make_node("Pad", ["k2", "pad_k2_12"], ["k2_12"]),
    helper.make_node("Pad", ["k3", "pad_k3_12"], ["k3_12"]),
    helper.make_node("Concat", ["pat12", "k2_12", "k3_12", "k4"],
                     ["kernels4"], axis=0),
    helper.make_node("Greater", ["H", "c0"], ["scale_ge1"]),
    helper.make_node("LessOrEqual", ["H", "cN4"], ["scale_le4"]),
    helper.make_node("And", ["scale_ge1", "scale_le4"], ["scale_valid"]),
    helper.make_node("Where", ["scale_valid", "scode", "qzp"], ["sprite_scode"]),
    helper.make_node("Reshape", ["sprite_scode", "sh10"], ["scode10"]),
    helper.make_node("Cast", ["scode10"], ["scode10_f"], to=TensorProto.FLOAT16),
    helper.make_node("TopK", ["scode10_f", "topk4"], ["sprite_codes_f", "sprite_idx"],
                     axis=0, largest=1, sorted=0),
    helper.make_node("Cast", ["sprite_codes_f"], ["sprite_codes"], to=TensorProto.UINT8),
    helper.make_node("Reshape", ["H", "sh10"], ["H10"]),
    helper.make_node("Reshape", ["mr_clip", "sh10"], ["mr10"]),
    helper.make_node("Reshape", ["mc", "sh10"], ["mc10"]),
    helper.make_node("Gather", ["H10", "sprite_idx"], ["Hs"], axis=0),
    helper.make_node("Gather", ["mr10", "sprite_idx"], ["mrs_f"], axis=0),
    helper.make_node("Gather", ["mc10", "sprite_idx"], ["mcs_f"], axis=0),
    helper.make_node("Clip", ["Hs", "one", "cN4"], ["Hs_clip"]),
    helper.make_node("Cast", ["Hs_clip"], ["Hs_i"], to=TensorProto.INT64),
    helper.make_node("Sub", ["Hs_i", "one_i64"], ["scale_idx"]),
    helper.make_node("Cast", ["mrs_f"], ["mrs"], to=TensorProto.INT64),
    helper.make_node("Cast", ["mcs_f"], ["mcs"], to=TensorProto.INT64),
    helper.make_node("Sub", ["eighteen_i64", "mrs"], ["bots"]),
    helper.make_node("Sub", ["eighteen_i64", "mcs"], ["rights"]),
]

renders = []
for i in range(4):
    idx = f"obj_idx{i}"
    inits.append(init(idx, np.array([i], np.int64)))
    vals = {}
    for src, tag in (("scale_idx", "si"), ("sprite_codes", "code"),
                     ("mrs", "top"), ("mcs", "left"),
                     ("bots", "bot"), ("rights", "right")):
        out = f"o{i}_{tag}"
        nodes.append(helper.make_node("Gather", [src, idx], [out], axis=0))
        vals[tag] = out
    ker, colored, pads, render = (f"o{i}_{x}" for x in
                                  ("kernel", "colored", "pads", "render"))
    nodes += [
        helper.make_node("Gather", ["kernels4", vals["si"]], [ker], axis=0),
        helper.make_node("Mul", [ker, vals["code"]], [colored]),
        helper.make_node("Concat", ["zeros2_i64", vals["top"], vals["left"],
                                    "zeros2_i64", vals["bot"], vals["right"]],
                         [pads], axis=0),
        helper.make_node("Pad", [colored, pads], [render]),
    ]
    renders.append(render)
    m.graph.value_info.append(helper.make_tensor_value_info(
        render, TensorProto.UINT8, [1, 1, 30, 30]))

nodes += [
    helper.make_node("Max", ["grid"] + renders, ["outgrid"]),
    helper.make_node("Equal", ["outgrid", "cds"], ["output"]),
]

# Backward-prune the now-dead seed/scatter branch and its helpers.
needed = {"output"}
keep = []
for node in reversed(nodes):
    if any(o in needed for o in node.output):
        keep.append(node)
        needed.update(x for x in node.input if x)
keep.reverse()
used = {x for n in keep for x in n.input}
inits = [x for x in inits if x.name in used]
del m.graph.node[:]
m.graph.node.extend(keep)
del m.graph.initializer[:]
m.graph.initializer.extend(inits)
# Preserve only the explicit dynamic-Pad result declarations.
vis = [v for v in m.graph.value_info if v.name in renders]
del m.graph.value_info[:]
m.graph.value_info.extend(vis)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
