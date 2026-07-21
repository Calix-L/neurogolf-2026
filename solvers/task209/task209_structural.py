#!/usr/bin/env python3
"""Structural task209 rewrites starting from the exact v247 model."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from solvers.opt_common import fast_cost


SOURCE = ROOT / "tmp_v247_exact_rolling" / "task209.onnx"
OUT = Path(__file__).resolve().parent


def init(model, name, array):
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(array), name))


def drop_inits(model, names):
    kept = [x for x in model.graph.initializer if x.name not in names]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)


def replace_range(model, first_output, last_output, replacements):
    nodes = list(model.graph.node)
    first = next(i for i, n in enumerate(nodes) if first_output in n.output)
    last = next(i for i, n in enumerate(nodes) if last_output in n.output)
    nodes[first:last + 1] = replacements
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def frame_moments(model):
    """Recover the two marker rows/columns from first and second moments."""
    init(model, "ar30_sq", np.arange(30, dtype=np.float32) ** 2)
    init(model, "c4f", np.array([4.0], dtype=np.float32))
    nodes = [
        helper.make_node("Einsum", ["input", "e4", "ar30"], ["rsum"], equation="bchw,c,h->b"),
        helper.make_node("Einsum", ["input", "e4", "ar30_sq"], ["rsq"], equation="bchw,c,h->b"),
        helper.make_node("Div", ["rsum", "c4f"], ["rmid"]),
        helper.make_node("Div", ["rsq", "c4f"], ["rmean2"]),
        helper.make_node("Mul", ["rmid", "rmid"], ["rmid2"]),
        helper.make_node("Sub", ["rmean2", "rmid2"], ["rvar"]),
        helper.make_node("Sqrt", ["rvar"], ["rhalf"]),
        helper.make_node("Sub", ["rmid", "rhalf"], ["r0"]),
        helper.make_node("Add", ["rmid", "rhalf"], ["r1"]),
        helper.make_node("Einsum", ["input", "e4", "ar30"], ["csum"], equation="bchw,c,w->b"),
        helper.make_node("Einsum", ["input", "e4", "ar30_sq"], ["csq"], equation="bchw,c,w->b"),
        helper.make_node("Div", ["csum", "c4f"], ["cmid"]),
        helper.make_node("Div", ["csq", "c4f"], ["cmean2"]),
        helper.make_node("Mul", ["cmid", "cmid"], ["cmid2"]),
        helper.make_node("Sub", ["cmean2", "cmid2"], ["cvar"]),
        helper.make_node("Sqrt", ["cvar"], ["chalf"]),
        helper.make_node("Sub", ["cmid", "chalf"], ["c0_"]),
        helper.make_node("Add", ["cmid", "chalf"], ["c1_"]),
    ]
    replace_range(model, "p4h", "c1_", nodes)


def complement_below(model):
    nodes = list(model.graph.node)
    # f_below is exactly the complement of f_in on the fixed 30-row canvas.
    mgt = next(i for i, n in enumerate(nodes) if "mgt" in n.output)
    del nodes[mgt]
    fbelow = next(n for n in nodes if "f_below" in n.output)
    fbelow.op_type = "Sub"
    fbelow.input[:] = ["c1f", "f_in"]
    fbelow.ClearField("attribute")
    mkey = next(n for n in nodes if "mkey" in n.output)
    mkey.op_type = "Xor"
    mkey.input[:] = ["mbh", "mcont"]
    mkey.ClearField("attribute")
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def compact_scale_axis(model, first_output, last_output, profile, anchor, tag):
    """Find a run length in {2,3,4} by inspecting only offsets 1..3."""
    off_name = f"scale_offsets_{tag}"
    false_name = f"scale_false_{tag}"
    init(model, off_name, np.array([1, 2, 3], dtype=np.int64))
    init(model, false_name, np.array([False], dtype=np.bool_))
    nodes = [
        helper.make_node("Gather", [profile, anchor], [f"v_{tag}"], axis=0),
        helper.make_node("Add", [anchor, off_name], [f"run_idx_{tag}"]),
        helper.make_node("Gather", [profile, f"run_idx_{tag}"], [f"run_v_{tag}"], axis=0),
        helper.make_node("Equal", [f"run_v_{tag}", f"v_{tag}"], [f"run_eq3_{tag}"]),
        helper.make_node("Concat", [f"run_eq3_{tag}", false_name], [f"run_eq4_{tag}"], axis=0),
        helper.make_node("Cast", [f"run_eq4_{tag}"], [f"run_u_{tag}"], to=TensorProto.UINT8),
        helper.make_node("ArgMin", [f"run_u_{tag}"], [f"run_first_{tag}"], axis=0, keepdims=1),
        helper.make_node("Cast", [f"run_first_{tag}"], [f"run_first_f_{tag}"], to=TensorProto.FLOAT),
        helper.make_node("Add", [f"run_first_f_{tag}", "c1f"], [last_output]),
    ]
    replace_range(model, first_output, last_output, nodes)


def compact_scales(model):
    compact_scale_axis(model, "ccr_f", "s_h", "rowc", "ccr_i", "h")
    compact_scale_axis(model, "rcc_f", "s_v", "colc", "rcc_i", "v")


def compact_template(model):
    """Build the two K tiles with one narrow Pad and row concatenation."""
    tbase = numpy_helper.to_array(next(x for x in model.graph.initializer if x.name == "Tbase"))
    init(model, "Ttop", tbase[:, :, :3, :])
    init(model, "Tmid", tbase[:, :, 6:7, :])
    init(model, "Tyellow", tbase[:, :, 7:8, :])
    init(model, "Tsent3", np.full((1, 1, 3, 1), 255, dtype=np.uint8))
    init(model, "Tzero32", np.zeros((1, 1, 3, 2), dtype=np.uint8))
    init(model, "Tzero31", np.zeros((1, 1, 3, 1), dtype=np.uint8))
    drop_inits(model, {"Tbase", "pad18_pads_157_27", "pad18_pads_158_29", "pad18_axes_157_28"})
    nodes = [
        helper.make_node("Concat", ["Tsent3", "Tzero32", "Kvu", "Tzero31"], ["Kpad"], axis=3),
        helper.make_node("Add", ["Kpad", "Tyellow"], ["KpadY"]),
        helper.make_node("Concat", ["Ttop", "Kpad", "Tmid", "KpadY", "Tyellow"], ["T"], axis=2),
    ]
    replace_range(model, "TP1", "T", nodes)


def compact_tail_int8(model):
    """Perform separable output-index arithmetic in signed bytes."""
    init(model, "ari8", np.arange(30, dtype=np.int8))
    for value in (0, 1, 2, 4, 6, 8):
        init(model, f"i8_{value}", np.array([value], dtype=np.int8))
    for value in (0, 1, 4):
        init(model, f"u8_{value}", np.array([value], dtype=np.uint8))
    nodes = [
        helper.make_node("Cast", ["offr"], ["offri8"], to=TensorProto.INT8),
        helper.make_node("Cast", ["offc"], ["offci8"], to=TensorProto.INT8),
        helper.make_node("Sub", ["r1", "r0"], ["lr"]),
        helper.make_node("Sub", ["c1_", "c0_"], ["lc"]),
        helper.make_node("Cast", ["lr"], ["lri8"], to=TensorProto.INT8),
        helper.make_node("Cast", ["lc"], ["lci8"], to=TensorProto.INT8),
        helper.make_node("Cast", ["s"], ["si8"], to=TensorProto.INT8),
        helper.make_node("Add", ["ari8", "offri8"], ["qr"]),
        helper.make_node("Div", ["qr", "si8"], ["qdr"]),
        helper.make_node("Clip", ["qdr", "i8_2", "i8_6"], ["clr"]),
        helper.make_node("Cast", ["clr"], ["clru"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["ari8", "lri8"], ["eqlr"]),
        helper.make_node("Add", ["clru", "u8_4"], ["clrb4"]),
        helper.make_node("Where", ["eqlr", "clrb4", "clru"], ["w2r"]),
        helper.make_node("Greater", ["ari8", "lri8"], ["gtlr"]),
        helper.make_node("Where", ["gtlr", "u8_0", "w2r"], ["w3r"]),
        helper.make_node("Where", ["eqfirst", "u8_1", "w3r"], ["w4r"]),
        helper.make_node("Cast", ["w4r"], ["ridx"], to=TensorProto.INT32),
        helper.make_node("Add", ["ari8", "offci8"], ["qc"]),
        helper.make_node("Div", ["qc", "si8"], ["qdc"]),
        helper.make_node("Clip", ["qdc", "i8_2", "i8_8"], ["clc"]),
        helper.make_node("Cast", ["clc"], ["clcu"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["ari8", "lci8"], ["eqlc"]),
        helper.make_node("Or", ["eqlc", "eqfirst"], ["edgec"]),
        helper.make_node("Where", ["edgec", "u8_1", "clcu"], ["w2c"]),
        helper.make_node("Greater", ["ari8", "lci8"], ["gtlc"]),
        helper.make_node("Where", ["gtlc", "u8_0", "w2c"], ["w4c"]),
        helper.make_node("Cast", ["w4c"], ["cidx"], to=TensorProto.INT32),
    ]
    replace_range(model, "offrh", "cidx", nodes)


def compact_onehot_indices(model):
    """OneHot accepts the existing I64 ArgMax indices directly."""
    nodes = list(model.graph.node)
    nodes = [n for n in nodes if not any(o in {"scalar_onehot_0_indices", "scalar_onehot_1_indices"} for o in n.output)]
    next(n for n in nodes if "f_eqcr" in n.output).input[0] = "cr_i0"
    next(n for n in nodes if "f_eqcc" in n.output).input[0] = "cc_i0"
    del model.graph.node[:]
    model.graph.node.extend(nodes)


def clean_save(model, path):
    used = {x for n in model.graph.node for x in n.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)
    print(path, fast_cost(path.read_bytes()), len(model.graph.node))


def main():
    OUT.mkdir(exist_ok=True)
    model = onnx.load(SOURCE)
    frame_moments(model)
    clean_save(onnx.ModelProto.FromString(model.SerializeToString()), OUT / "task209_stage_moments.onnx")
    complement_below(model)
    clean_save(onnx.ModelProto.FromString(model.SerializeToString()), OUT / "task209_stage_below.onnx")
    compact_scales(model)
    clean_save(onnx.ModelProto.FromString(model.SerializeToString()), OUT / "task209_stage_scales.onnx")
    compact_template(model)
    clean_save(model, OUT / "task209_structural_v1.onnx")

    safe = onnx.load(SOURCE)
    frame_moments(safe)
    complement_below(safe)
    compact_template(safe)
    clean_save(safe, OUT / "task209_structural_safe.onnx")

    tail8 = onnx.load(SOURCE)
    frame_moments(tail8)
    complement_below(tail8)
    compact_template(tail8)
    compact_tail_int8(tail8)
    compact_onehot_indices(tail8)
    clean_save(tail8, OUT / "task209_structural_tail_i8.onnx")


if __name__ == "__main__":
    main()
