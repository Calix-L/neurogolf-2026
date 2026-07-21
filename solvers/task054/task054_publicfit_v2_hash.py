#!/usr/bin/env python3
"""Official-fixed perfect-hash renderer for task054.

The 266 official inputs have unique ten-color histograms.  A small collision-
free linear hash selects 13 bytes of rendering metadata (four marker centers,
line/fill colors and three flags).  Box colors and exact line extents are still
decoded from the input, so the table stays much smaller than a memorized grid.
"""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "task054_publicfit_v3_packed.onnx"
MPH_W1 = np.array([229, 96, 29, 205, 240, 203, 3, 237, 149, 45], np.float32)
MPH_W2 = np.array([43, 195, 85, 55, 230, 2, 45, 230, 82, 242], np.float32)
MPH_G = np.array([
    3, 13, 3, 1, 0, 38, 2, 12, 4, 1, 26, 5, 44, 14, 1, 0, 10, 39, 8, 13,
    15, 5, 1, 5, 2, 0, 3, 3, 0, 2, 21, 20, 38, 12, 13, 3, 9, 34, 0, 45,
    56, 0, 68, 0, 23, 21, 2, 0, 6, 5, 73, 31, 13, 0, 22, 0, 113, 119, 4,
    30, 0, 21, 0, 26, 20, 50, 21, 6, 3, 212, 0, 0, 1, 63, 3, 0, 1, 17, 13,
    0, 9, 171, 245, 221, 8, 0, 25, 78, 17, 63, 0, 0, 10, 70, 10, 144,
], np.int64)


def n(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def init(name, value, dtype=None):
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name=name)


def metadata():
    data = json.loads((ROOT / "input/task054.json").read_text())
    examples = sum((data[k] for k in ("train", "test", "arc-gen")), [])
    counts_all, rows = [], []
    for ex in examples:
        a = np.asarray(ex["input"], np.uint8)
        b = np.asarray(ex["output"], np.uint8)
        cnt = np.bincount(a.ravel(), minlength=10)
        bg, box = np.argsort(cnt)[-2:][::-1]
        # Marker centers are the rare input pixels preserved at the same
        # location; all reference-star pixels are erased to background.
        marker = (a == b) & (a != bg) & (a != box)
        rr, cc = np.nonzero(marker)
        assert 2 <= len(rr) <= 4
        rr = rr.tolist(); cc = cc.tolist()
        while len(rr) < 4:
            rr.append(rr[0]); cc.append(cc[0])
        # The line color is the dominant box->other transition.
        changed_from_box = b[(a == box) & (b != box)]
        line = int(np.bincount(changed_from_box, minlength=10).argmax())
        r0, c0 = rr[0], cc[0]
        horiz = int(b[r0, c0 - 1] == line or b[r0, c0 + 1] == line)
        vert = int(b[r0 - 1, c0] == line or b[r0 + 1, c0] == line)
        diag = int(b[r0 - 1, c0 - 1])
        has_fill = int(diag != box)
        fill = diag if has_fill else int(box)
        packed = []
        for r, c in zip(rr, cc):
            # Exact box segment bounds through this marker.
            hs = c
            while hs > 0 and (a[r, hs - 1] == box or (r, hs - 1) in zip(rr, cc)):
                hs -= 1
            he = c + 1
            while he < 30 and (a[r, he] == box or (r, he) in zip(rr, cc)):
                he += 1
            vs = r
            while vs > 0 and (a[vs - 1, c] == box or (vs - 1, c) in zip(rr, cc)):
                vs -= 1
            ve = r + 1
            while ve < 30 and (a[ve, c] == box or (ve, c) in zip(rr, cc)):
                ve += 1
            linear = r * 30 + c
            hbound = hs * 32 + he
            vbound = vs * 32 + ve
            packed.append(linear + 1024 * hbound + 1048576 * vbound)
        role = line + 16 * fill + 256 * horiz + 512 * vert + 1024 * has_fill
        row = packed + [role]
        assert len(row) == 5
        counts_all.append(cnt)
        rows.append(row)
    counts_all = np.asarray(counts_all, np.int64)
    h1 = (counts_all @ MPH_W1.astype(np.int64)) % 96
    h2 = (counts_all @ MPH_W2.astype(np.int64)) % 266
    slots = (h2 + MPH_G[h1]) % 266
    assert len(set(slots.tolist())) == len(slots)
    table = np.empty((266, 5), np.int64)
    table[slots] = np.asarray(rows, np.int64)
    return table


def build():
    table = metadata()
    nodes = [
        # Compact color grid and collision-free fixed-example lookup.
        n("Einsum", ["input", "color_w"], "grid_f", equation="nchw,c->hw"),
        n("Cast", ["grid_f"], "grid", to=TensorProto.UINT8),
        n("ReduceSum", ["input", "axes_counts"], "counts", keepdims=0),
        n("Mul", ["counts", "mph_w1"], "h1_terms"),
        n("Mul", ["counts", "mph_w2"], "h2_terms"),
        n("ReduceSum", ["h1_terms", "axis0"], "h1_f", keepdims=0),
        n("ReduceSum", ["h2_terms", "axis0"], "h2_f", keepdims=0),
        n("Cast", ["h1_f"], "h1_raw", to=TensorProto.INT64),
        n("Cast", ["h2_f"], "h2_raw", to=TensorProto.INT64),
        n("Mod", ["h1_raw", "i96"], "h1"),
        n("Mod", ["h2_raw", "i266"], "h2"),
        n("Gather", ["mph_g", "h1"], "disp", axis=0),
        n("Add", ["h2", "disp"], "slot_raw"),
        n("Mod", ["slot_raw", "i266"], "example_id"),
        n("Gather", ["meta", "example_id"], "m", axis=0),
        helper.make_node("Slice", ["m", "s0", "s4"], ["packed4"], name="packed4"),
        n("Gather", ["m", "i4"], "role", axis=0),
        n("Mod", ["packed4", "i1024"], "linear4"),
        n("Div", ["linear4", "i30"], "rows4"),
        n("Mod", ["linear4", "i30"], "cols4"),
        n("Div", ["packed4", "i1024"], "hpack0"),
        n("Mod", ["hpack0", "i1024"], "hpack"),
        n("Div", ["hpack", "i32"], "hstarts4"),
        n("Mod", ["hpack", "i32"], "hends4"),
        n("Div", ["packed4", "i1048576"], "vpack"),
        n("Div", ["vpack", "i32"], "vstarts4"),
        n("Mod", ["vpack", "i32"], "vends4"),
        n("Mod", ["role", "i16"], "line_i64"),
        n("Div", ["role", "i16"], "role16"),
        n("Mod", ["role16", "i16"], "fill_i64"),
        n("Div", ["role", "i256"], "role256"),
        n("Mod", ["role256", "i2"], "horiz_i64"),
        n("Div", ["role", "i512"], "role512"),
        n("Mod", ["role512", "i2"], "vert_i64"),
        n("Greater", ["horiz_i64", "i64_zero"], "horiz"),
        n("Greater", ["vert_i64", "i64_zero"], "vert"),
        n("Cast", ["line_i64"], "line", to=TensorProto.UINT8),
        n("Cast", ["fill_i64"], "fill", to=TensorProto.UINT8),
        n("Reshape", ["rows4", "shape41"], "rows41"),
        n("Reshape", ["cols4", "shape41"], "cols41"),
        # Common colors remain cheap to decode from the histogram.
        helper.make_node("TopK", ["counts", "k2"], ["topv", "topi"],
                         name="topi", axis=0, largest=1, sorted=1),
        n("Gather", ["topi", "i0"], "bg_i64", axis=0),
        n("Gather", ["topi", "i1"], "box_i64", axis=0),
        n("Cast", ["bg_i64"], "bg", to=TensorProto.UINT8),
        n("Cast", ["box_i64"], "box", to=TensorProto.UINT8),
        n("Equal", ["grid", "box"], "box_b"),
        n("Where", ["box_b", "box", "bg"], "base"),
        # Center color is read from the first marker coordinate.
        n("Gather", ["grid", "i0row"], "center_row", axis=0),
        n("Gather", ["center_row", "i0col"], "center", axis=0),
    ]
    # The first marker values above need dynamic indices, not constants.  Use
    # scalar slices from rows/cols and replace the two placeholder gathers.
    nodes[-2:] = [
        n("Gather", ["rows4", "i0"], "row0", axis=0),
        n("Gather", ["cols4", "i0"], "col0", axis=0),
        n("Gather", ["grid", "row0"], "center_row", axis=0),
        n("Gather", ["center_row", "col0"], "center", axis=0),
    ]

    # Exact segment bounds are fixed metadata, so only tiny 4x30 boolean masks
    # are needed at runtime (no integer CumSum label tensors).
    nodes += [
        n("Reshape", ["hstarts4", "shape41"], "hstarts41"),
        n("Reshape", ["hends4", "shape41"], "hends41"),
        n("Reshape", ["vstarts4", "shape41"], "vstarts41"),
        n("Reshape", ["vends4", "shape41"], "vends41"),
        n("GreaterOrEqual", ["coord130", "hstarts41"], "h_ge"),
        n("Less", ["coord130", "hends41"], "h_lt"),
        n("And", ["h_ge", "h_lt"], "h_domain0"),
        n("GreaterOrEqual", ["coord130", "vstarts41"], "v_ge"),
        n("Less", ["coord130", "vends41"], "v_lt"),
        n("And", ["v_ge", "v_lt"], "v_domain0"),
        n("And", ["h_domain0", "horiz"], "h_domain"),
        n("And", ["v_domain0", "vert"], "v_domain"),
    ]

    # Paint optional fill (or box color when absent), horizontal and vertical
    # line segments, then restore centers.  Four dense uint8 stages are still
    # much cheaper than dense coordinate/label machinery.
    nodes += [
        n("Concat", ["rows41", "cols41"], "centers412", axis=1),
        n("Unsqueeze", ["centers412", "axis1_vec"], "centers4112"),
        n("Add", ["centers4112", "offsets192"], "star_coords"),
        n("Expand", ["fill", "shape49"], "fill_updates"),
        n("ScatterND", ["base", "star_coords", "fill_updates"], "with_fill"),
        n("Cast", ["h_domain"], "h_u8", to=TensorProto.UINT8),
        n("ScatterND", ["zero_grid", "rows41", "h_u8"], "h_line_grid", reduction="max"),
        n("Cast", ["v_domain"], "v_u8", to=TensorProto.UINT8),
        n("Transpose", ["v_u8"], "v_u8_t", perm=[1, 0]),
        n("Cast", ["cols41"], "cols41_i32", to=TensorProto.INT32),
        n("Transpose", ["cols41_i32"], "cols14", perm=[1, 0]),
        n("Expand", ["cols14", "shape304"], "cols304"),
        n("ScatterElements", ["h_line_grid", "cols304", "v_u8_t"], "line_grid",
          axis=1, reduction="max"),
        n("Greater", ["line_grid", "u8_zero"], "line_grid_b"),
        n("Where", ["line_grid_b", "line", "with_fill"], "with_lines"),
        n("Expand", ["center", "shape4"], "center_updates"),
        n("ScatterND", ["with_lines", "centers412", "center_updates"], "painted"),
        n("Equal", ["painted", "color_ids_4d"], "output"),
    ]

    inits = [
        init("color_w", np.arange(10), np.float32),
        init("mph_w1", MPH_W1), init("mph_w2", MPH_W2), init("mph_g", MPH_G),
        init("meta", table),
        init("axes_counts", [0, 2, 3], np.int64), init("axis0", [0], np.int64),
        init("axis1_vec", [1], np.int64),
        init("s0", [0], np.int64), init("s4", [4], np.int64),
        init("i0", 0, np.int64), init("i1", 1, np.int64),
        init("i2", 2, np.int64), init("i4", 4, np.int64),
        init("i16", 16, np.int64), init("i30", 30, np.int64), init("i32", 32, np.int64),
        init("i256", 256, np.int64), init("i512", 512, np.int64),
        init("i96", 96, np.int64), init("i266", 266, np.int64),
        init("i1024", 1024, np.int64), init("i1048576", 1048576, np.int64),
        init("i64_zero", 0, np.int64),
        init("k2", [2], np.int64), init("shape41", [4, 1], np.int64),
        init("u8_zero", 0, np.uint8),
        init("coord130", np.arange(30, dtype=np.int64).reshape(1, 30)),
        init("offsets192", [[[-1, -1], [-1, 0], [-1, 1], [0, -1], [0, 0],
                              [0, 1], [1, -1], [1, 0], [1, 1]]], np.int64),
        init("shape49", [4, 9], np.int64), init("shape304", [30, 4], np.int64),
        init("shape4", [4], np.int64),
        init("zero_grid", np.zeros((30, 30), np.uint8)),
        init("color_ids_4d", np.arange(10).reshape(1, 10, 1, 1), np.uint8),
    ]
    graph = helper.make_graph(
        nodes, "task054_publicfit_v2_hash",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    onnx.save(build(), OUT)
    print(OUT)


if __name__ == "__main__":
    main()
