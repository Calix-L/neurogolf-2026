#!/usr/bin/env python3
"""Exact task219 solver by enumerating the tiny generator geometry."""

from pathlib import Path
import math

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v322_mechanical" / "task219.onnx"
OUTPUT = Path(__file__).with_name("task219_exact_hypotheses.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    # Keep the compact, already-audited cyan extraction and row-run detector.
    del model.graph.node[25:]
    keep_outputs = {name for node in model.graph.node for name in node.input if name}
    keep_outputs |= {name for node in model.graph.node for name in node.output if name}

    inits = {item.name: item for item in model.graph.initializer}
    def init(name, value, dtype=np.int64):
        inits[name] = numpy_helper.from_array(np.asarray(value, dtype=dtype), name)
        return name

    axes0 = init("hyp_axes0", [0])
    axes1 = init("hyp_axes1", [1])
    rows3 = init("hyp_rows3", [0, 1, 2])
    zero_u8 = init("hyp_zero_u8", np.uint8(0), np.uint8)
    one_u8 = init("hyp_one_u8", np.uint8(1), np.uint8)
    one_i32 = init("hyp_one_i32", np.int32(1), np.int32)
    zero_i64 = init("hyp_zero_i64", np.int64(0), np.int64)
    row14 = init("hyp_row14", np.int64(14), np.int64)
    row15 = init("hyp_row15", np.int64(15), np.int64)
    pad_out = init("hyp_pad_out", [0, 0, 15, 20])
    const255 = init("hyp_const255", np.uint8(255), np.uint8)
    arange = init("hyp_arange", np.arange(10, dtype=np.uint8).reshape(1, 10, 1, 1), np.uint8)
    zero_3x10 = init("hyp_zero_3x10", np.zeros((3, 10), np.uint8), np.uint8)

    nodes = list(model.graph.node)
    counter = [0]
    def name(tag):
        counter[0] += 1
        return f"hyp_{tag}_{counter[0]}"
    def node(op, inputs, tag, **attrs):
        out = name(tag)
        nodes.append(helper.make_node(op, inputs, [out], **attrs))
        return out
    def slice_cols(x, start, end, tag):
        s = init(f"hyp_s_{start}", [start])
        e = init(f"hyp_e_{end}", [end])
        return node("Slice", [x, s, e, axes1], tag)
    def tile_cols(x, repeats, tag):
        rep = init(f"hyp_rep_{repeats}", [1, repeats])
        return node("Tile", [x, rep], tag)
    def crop10(x, tag):
        return slice_cols(x, 0, 10, tag)
    def exact(a, b, tag):
        eq = node("Equal", [a, b], tag + "_eq")
        ci = node("Cast", [eq], tag + "_i32", to=TensorProto.INT32)
        mn = node("ReduceMin", [ci], tag + "_min", axes=[0, 1], keepdims=0)
        return node("Equal", [mn, one_i32], tag)
    def exact_rows(a, b, rows, tag):
        eq = node("Equal", [a, b], tag + "_eq")
        rows2 = node("Unsqueeze", [rows, axes1], tag + "_rows2")
        inactive2 = node("Not", [rows2], tag + "_inactive2")
        masked = node("Or", [eq, inactive2], tag + "_masked")
        ci = node("Cast", [masked], tag + "_i32", to=TensorProto.INT32)
        mn = node("ReduceMin", [ci], tag + "_min", axes=[0, 1], keepdims=0)
        return node("Equal", [mn, one_i32], tag)
    def and2(a, b, tag):
        return node("And", [a, b], tag)
    def or2(a, b, tag):
        return node("Or", [a, b], tag)
    def lastcol_nonzero(x, width, tag):
        idx = init(f"hyp_last_{width}", np.int64(width - 1), np.int64)
        col = node("Gather", [x, idx], tag + "_col", axis=1)
        mx = node("ReduceMax", [col], tag + "_max", axes=[0], keepdims=0)
        return node("Equal", [mx, one_u8], tag)

    patterns = []
    starts = []
    presents = []
    # The first occupied row always belongs to the reference group.  Candidate
    # target groups are then screened at every possible row, which also handles
    # legal patterns with an empty middle row (the old run detector split those).
    idx0 = init("hyp_group_0", np.int64(0), np.int64)
    ref_start = node("Gather", ["top6_indices", idx0], "g0_start")
    ref_rows = node("Add", [ref_start, rows3], "g0_rows")
    ref_pat = node("Gather", ["r7u8p", ref_rows], "g0_pattern", axis=0)
    patterns.append(ref_pat); starts.append(ref_start); presents.append("top6_present_b")
    for row in range(15):
        start = init(f"hyp_scan_row_{row}", np.int64(row), np.int64)
        rr = node("Add", [start, rows3], f"r{row}_rows")
        pat = node("Gather", ["r7u8p", rr], f"r{row}_pattern", axis=0)
        patterns.append(pat); starts.append(start); presents.append(one_u8)

    hypotheses = []
    matches = {}
    outputs = {}
    hidx = 0
    for aw in (1, 2):
      for bw in (1, 2):
       for cw in (1, 2):
        for m0 in (1, 2):
            q0 = aw * m0
            if q0 + bw + cw > 10:
                continue
            tag = f"h{hidx}_a{aw}b{bw}c{cw}m{m0}"
            a = slice_cols(patterns[0], 0, aw, tag + "_A")
            b = slice_cols(patterns[0], q0, q0 + bw, tag + "_B")
            c = slice_cols(patterns[0], q0 + bw, q0 + bw + cw, tag + "_C")
            crows_u8 = node("ReduceMax", [c], tag + "_crows_u8", axes=[1], keepdims=0)
            crows = node("Equal", [crows_u8, one_u8], tag + "_crows")
            at0 = tile_cols(a, m0, tag + "_At0")
            ct0 = tile_cols(c, math.ceil((10 - q0 - bw) / cw) + 1, tag + "_Ct0")
            refcat = node("Concat", [at0, b, ct0], tag + "_refcat", axis=1)
            refexp = crop10(refcat, tag + "_refexp")
            valid = exact(patterns[0], refexp, tag + "_refexact")
            valid = and2(valid, lastcol_nonzero(a, aw, tag + "_amax"), tag + "_v1")
            valid = and2(valid, lastcol_nonzero(b, bw, tag + "_bmax"), tag + "_v2")
            valid = and2(valid, lastcol_nonzero(c, cw, tag + "_cmax"), tag + "_v3")
            for group in range(1, len(patterns)):
                for mt in (1, 2):
                    q = aw * mt
                    at = tile_cols(a, mt, f"{tag}_g{group}m{mt}_At")
                    ab = node("Concat", [at, b], f"{tag}_g{group}m{mt}_AB", axis=1)
                    pad = init(f"hyp_pad_ab_{q+bw}", [0, 0, 0, 10 - q - bw])
                    ab10 = node("Pad", [ab, pad, zero_u8], f"{tag}_g{group}m{mt}_AB10")
                    mtch = exact(patterns[group], ab10, f"{tag}_g{group}m{mt}_match")
                    ct = tile_cols(c, math.ceil((10 - q - bw) / cw) + 1,
                                   f"{tag}_g{group}m{mt}_Ct")
                    outcat = node("Concat", [at, b, ct], f"{tag}_g{group}m{mt}_outcat", axis=1)
                    out10 = crop10(outcat, f"{tag}_g{group}m{mt}_out10")
                    matches[(hidx, group, mt)] = mtch
                    outputs[(hidx, group, mt)] = out10
            hypotheses.append(valid)
            hidx += 1

    all_indices = []
    all_updates = []
    for group in range(1, len(patterns)):
        score_parts = []
        bank_parts = []
        candidate_index = 0
        for h in range(hidx):
            for mt in (1, 2):
                ok = and2(hypotheses[h], matches[(h, group, mt)], f"g{group}_h{h}m{mt}_ok")
                after_ref = node("Greater", [starts[group], ref_start],
                                 f"g{group}_after_ref")
                ok = and2(ok, after_ref, f"g{group}_h{h}m{mt}_after")
                priority = init(f"hyp_priority_{hidx*2-candidate_index}",
                                np.int64(hidx * 2 - candidate_index), np.int64)
                score = node("Where", [ok, priority, zero_i64], f"g{group}_score")
                score_parts.append(node("Unsqueeze", [score, axes0], f"g{group}_score_u"))
                bank_parts.append(node("Unsqueeze", [outputs[(h, group, mt)], axes0],
                                       f"g{group}_bank_u"))
                candidate_index += 1
        scores = node("Concat", score_parts, f"g{group}_scores", axis=0)
        bank = node("Concat", bank_parts, f"g{group}_bank", axis=0)
        chosen = node("ArgMax", [scores], f"g{group}_chosen", axis=0, keepdims=0)
        update = node("Gather", [bank, chosen], f"g{group}_update", axis=0)
        best_score = node("ReduceMax", [scores], f"g{group}_best_score", axes=[0], keepdims=0)
        active = node("Greater", [best_score, zero_i64], f"g{group}_active")
        update = node("Where", [active, update, zero_3x10], f"g{group}_active_update")
        rr = node("Add", [starts[group], rows3], f"g{group}_scatter_rows")
        valid_rows = node("Less", [rr, row15], f"g{group}_valid_rows")
        valid2 = node("Unsqueeze", [valid_rows, axes1], f"g{group}_valid2")
        update = node("Where", [valid2, update, zero_3x10], f"g{group}_clip_update")
        rr = node("Min", [rr, row14], f"g{group}_clip_rows")
        all_indices.append(node("Unsqueeze", [rr, axes1], f"g{group}_indices"))
        all_updates.append(update)

    indices = node("Concat", all_indices, "all_indices", axis=0)
    updates = node("Concat", all_updates, "all_updates", axis=0)
    colour15 = node("ScatterND", ["cyan8_c", indices, updates], "colour15", reduction="max")
    colour30 = node("Pad", [colour15, pad_out, const255], "colour30")
    output = helper.make_node("Equal", [colour30, arange], ["output"])
    nodes.append(output)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {x for n in nodes for x in n.input if x}
    del model.graph.initializer[:]
    model.graph.initializer.extend(item for key, item in inits.items() if key in used)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
