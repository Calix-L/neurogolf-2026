#!/usr/bin/env python3
"""Direct 5x5 quadrant completion for ARC-GEN b775ac94 / task285."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v140_best_merge/task285.onnx"
OUT = Path(__file__).resolve().parent / "task285_direct_quadrant.onnx"


def n(op, inputs, out, **attrs):
    return helper.make_node(op, inputs, [out], name=out, **attrs)


def ini(name, value, dtype=None):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name)


def build():
    m = onnx.load(SOURCE)
    old = list(m.graph.node)
    arrays = {x.name: numpy_helper.to_array(x) for x in m.graph.initializer}

    # The inherited candidate compactor asks TopK for 31 entries.  Small
    # one-sprite examples pad that list with zero-valued border locations, so
    # its speculative 8-neighbour Gather can go out of range before `avalid`
    # masks the slot.  Clamp only the speculative neighbour indices.
    old[8].output[0] = "nidx_raw"
    old[9].input[1] = "nidx"
    nodes = old[:9] + [n("Clip", ["nidx_raw", "i0", "i899"], "nidx")] + old[9:26]

    nodes += [
        # Exact source-quadrant signs from the two differently-colored center
        # neighbours: left/up difference means the creature grows right/down.
        # A centre color may be zero.  Include diagonal centre cells when
        # deciding whether the opposite centre row/column exists.
        n("Gather", ["diffu", "si"], "d8_sel", axis=1),
        n("Transpose", ["d8_sel"], "d8", perm=[1, 0]),
        n("Gather", ["d8", "left_center_idx"], "dleft3", axis=1),
        n("Gather", ["d8", "upper_center_idx"], "dup3", axis=1),
        n("ReduceMax", ["dleft3", "axis1v"], "dleft", keepdims=0),
        n("ReduceMax", ["dup3", "axis1v"], "dup", keepdims=0),
        n("Greater", ["dleft", "u80"], "has_left"),
        n("Greater", ["dup", "u80"], "has_up"),
        n("Where", ["has_left", "i1", "im1"], "csign"),
        n("Where", ["has_up", "i1", "im1"], "rsign"),
        n("Reshape", ["a", "shape3"], "a3"),
        n("Reshape", ["acol", "shape3"], "acol3"),
        # TopK pads the three anchor slots on one/two-sprite cases.  Keep the
        # speculative 5x5 Gather in bounds even though those slots are masked.
        n("Where", ["avalid", "a3", "i450"], "apos"),
        n("Unsqueeze", ["rsign", "axis1v"], "rsign31"),
        n("Unsqueeze", ["csign", "axis1v"], "csign31"),
        n("Mul", ["rsign31", "r25"], "rrel"),
        n("Mul", ["rrel", "i30"], "rrel30"),
        n("Mul", ["csign31", "c25"], "crel"),
        n("Unsqueeze", ["a3", "axis1v"], "a31"),
        n("Unsqueeze", ["apos", "axis1v"], "apos31"),
        n("Add", ["apos31", "rrel30"], "wr"),
        n("Add", ["wr", "crel"], "widx"),
        n("Gather", ["g_normal", "widx"], "wcol"),
        n("Unsqueeze", ["acol3", "axis1v"], "acol31"),
        n("Equal", ["wcol", "acol31"], "member_b"),
        n("Cast", ["member_b"], "member_u", to=TensorProto.UINT8),
        n("Reshape", ["member_u", "shape3155"], "member_2d"),
        n("Mul", ["member_2d", "seed_corner"], "conn0"),
    ]
    prev = "conn0"
    # Eight pixels can have graph distance seven in the worst continuous
    # creature, so seven constrained 8-neighbour expansions are exact.
    for i in range(7):
        nodes += [
            n("MaxPool", [prev], f"pool{i}", kernel_shape=[3, 3],
              pads=[1, 1, 1, 1], strides=[1, 1]),
            n("Min", [f"pool{i}", "member_2d"], f"conn{i+1}"),
        ]
        prev = f"conn{i+1}"
    nodes += [
        n("Reshape", [prev, "shape325"], "conn_flat"),
        n("Cast", ["conn_flat"], "conn_f16", to=TensorProto.FLOAT16),
        helper.make_node("TopK", ["conn_f16", "k9"], ["member_vals", "member_idx"],
                         name="member_topk", axis=1, largest=1, sorted=1),
        n("Greater", ["member_vals", "f0"], "member_valid"),
        n("Gather", ["r25flat", "member_idx"], "mr", axis=0),
        n("Gather", ["c25flat", "member_idx"], "mc", axis=0),
        n("Mul", ["rsign31", "mr"], "mrs"),
        n("Mul", ["mrs", "i30"], "mrs30"),
        n("Mul", ["csign31", "mc"], "mcs"),
        # Other three 2x2-center positions and their colors.
        n("Sub", ["a3", "csign"], "hc"),
        n("Mul", ["rsign", "i30"], "rstep"),
        n("Sub", ["a3", "rstep"], "vc"),
        n("Sub", ["vc", "csign"], "dc"),
        n("Gather", ["g_normal", "hc"], "hcolor", axis=0),
        n("Gather", ["g_normal", "vc"], "vcolor", axis=0),
        n("Gather", ["g_normal", "dc"], "dcolor", axis=0),
        n("Unsqueeze", ["hc", "axis1v"], "hc31"),
        n("Unsqueeze", ["vc", "axis1v"], "vc31"),
        n("Unsqueeze", ["dc", "axis1v"], "dc31"),
        n("Sub", ["hc31", "mcs"], "ht0"),
        n("Add", ["ht0", "mrs30"], "ht"),
        n("Sub", ["vc31", "mrs30"], "vt0"),
        n("Add", ["vt0", "mcs"], "vt"),
        n("Sub", ["dc31", "mrs30"], "dt0"),
        n("Sub", ["dt0", "mcs"], "dt"),
        # Invalid TopK padding writes the already-present source anchor/color.
        n("Unsqueeze", ["avalid", "axis1v"], "avalid31"),
        n("And", ["member_valid", "avalid31"], "valid"),
        # A black quadrant is absent, not a set of zero writes: a geometric
        # black quadrant may overlap another sprite's colored output.
        n("Greater", ["hcolor", "u80"], "hshown"),
        n("Greater", ["vcolor", "u80"], "vshown"),
        n("Greater", ["dcolor", "u80"], "dshown"),
        n("Unsqueeze", ["hshown", "axis1v"], "hshown31"),
        n("Unsqueeze", ["vshown", "axis1v"], "vshown31"),
        n("Unsqueeze", ["dshown", "axis1v"], "dshown31"),
        n("And", ["valid", "hshown31"], "hvalid"),
        n("And", ["valid", "vshown31"], "vvalid"),
        n("And", ["valid", "dshown31"], "dvalid"),
        n("Where", ["hvalid", "ht", "a31"], "ht_safe"),
        n("Where", ["vvalid", "vt", "a31"], "vt_safe"),
        n("Where", ["dvalid", "dt", "a31"], "dt_safe"),
        n("Unsqueeze", ["ht_safe", "axis2v"], "htu"),
        n("Unsqueeze", ["vt_safe", "axis2v"], "vtu"),
        n("Unsqueeze", ["dt_safe", "axis2v"], "dtu"),
        n("Concat", ["htu", "vtu", "dtu"], "target3", axis=2),
        n("Reshape", ["target3", "shape72"], "target_flat"),
        n("Unsqueeze", ["hcolor", "axis1v"], "hcolor31"),
        n("Unsqueeze", ["vcolor", "axis1v"], "vcolor31"),
        n("Unsqueeze", ["dcolor", "axis1v"], "dcolor31"),
        n("Where", ["hvalid", "hcolor31", "acol31"], "hval"),
        n("Where", ["vvalid", "vcolor31", "acol31"], "vval"),
        n("Where", ["dvalid", "dcolor31", "acol31"], "dval"),
        n("Unsqueeze", ["hval", "axis2v"], "hvalu"),
        n("Unsqueeze", ["vval", "axis2v"], "vvalu"),
        n("Unsqueeze", ["dval", "axis2v"], "dvalu"),
        n("Concat", ["hvalu", "vvalu", "dvalu"], "values3", axis=2),
        n("Reshape", ["values3", "shape72"], "values_flat"),
        n("ScatterElements", ["g", "target_flat", "values_flat"], "newg", axis=0),
        n("Reshape", ["newg", "sh2d"], "out2d"),
        n("Equal", ["out2d", "ar10"], "output"),
    ]

    # Retain live old constants and add compact direct-rule tables.
    used = {x for z in nodes for x in z.input}
    kept = [x for x in m.graph.initializer if x.name in used]
    kept += [
        ini("left_center_idx", [0, 4, 6], np.int64),
        ini("upper_center_idx", [2, 4, 5], np.int64),
        ini("i1", 1, np.int32), ini("im1", -1, np.int32), ini("i30", 30, np.int32),
        ini("i0", 0, np.int32), ini("i899", 899, np.int32),
        ini("i450", 450, np.int32),
        ini("shape3", [3], np.int64), ini("axis1v", [1], np.int64),
        ini("axis2v", [2], np.int64), ini("shape3155", [3, 1, 5, 5], np.int64),
        ini("shape325", [3, 25], np.int64), ini("shape72", [81], np.int64),
        ini("r25", np.repeat(np.arange(5, dtype=np.int32), 5)[None, :]),
        ini("c25", np.tile(np.arange(5, dtype=np.int32), 5)[None, :]),
        ini("r25flat", np.repeat(np.arange(5, dtype=np.int32), 5)),
        ini("c25flat", np.tile(np.arange(5, dtype=np.int32), 5)),
        ini("seed_corner", np.pad(np.ones((1, 1, 1, 1), np.uint8),
                                    ((0, 0), (0, 0), (0, 4), (0, 4)))),
    ]
    del m.graph.node[:]; m.graph.node.extend(nodes)
    del m.graph.initializer[:]; m.graph.initializer.extend(kept)
    del m.graph.value_info[:]
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m, full_check=True)
    return m


def main():
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUT)
    print(OUT)


if __name__ == "__main__":
    main()
