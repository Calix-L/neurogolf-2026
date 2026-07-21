#!/usr/bin/env python3
"""Classify every task096 arm directly from count and 2-D moments."""
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SRC = HERE / "task096_hash_moment.onnx"
OUT = HERE / "task096_full_moment_hash.onnx"

# Hash verified over every legal clipped object for all generated grid sizes,
# plus the one-cell out-of-range centres present in the official fixed cases.
MOD, A_N, A_V, A_NV = 401, 360, 197, 180


def legal_keys():
    keys = defaultdict(set)
    for height in range(13, 20):
        for width in range(13, 20):
            for radius in range(1, 6):
                lengths = [2] if radius in (1, 2) else range(2, radius + 1)
                for length in lengths:
                    for row in range(-1, height + 1):
                        for col in range(-1, width + 1):
                            pixels, quadrants = set(), 0
                            for dr, dc in ((-radius, -radius), (-radius, radius),
                                           (radius, -radius), (radius, radius)):
                                visible = 0
                                for i in range(length):
                                    points = (
                                        (dr, dc + (i if dc < 0 else -i)),
                                        (dr + (i if dr < 0 else -i), dc),
                                    )
                                    for rr, cc in points:
                                        r, c = row + rr, col + cc
                                        if 0 <= r < height and 0 <= c < width:
                                            pixels.add((r, c)); visible = 1
                                quadrants += visible
                            if quadrants < 2 or not pixels:
                                continue
                            n = len(pixels)
                            sr = sum(r for r, _ in pixels)
                            sc = sum(c for _, c in pixels)
                            vr = n * sum(r * r for r, _ in pixels) - sr * sr
                            vc = n * sum(c * c for _, c in pixels) - sc * sc
                            keys[(n, max(vr, vc))].add(radius * 8 + length)
    assert all(len(codes) == 1 for codes in keys.values())
    return {key: next(iter(codes)) for key, codes in keys.items()}


def main():
    m = onnx.load(SRC)
    g = m.graph
    old = list(g.node)
    tail = old[next(i for i, n in enumerate(old) if n.output == ["radius_raw_u8"]):]

    prefix = [
        helper.make_node("Einsum", ["input"], ["channel_count"], equation="nchw->c"),
        helper.make_node("ArgMax", ["channel_count"], ["bg_idx_i64"], axis=0, keepdims=0),
        helper.make_node("Equal", ["color_idx_i64", "bg_idx_i64"], ["bg_channel"]),
        helper.make_node("Where", ["bg_channel", "neg_one_f32", "channel_count"],
                         ["non_bg_count"]),
        helper.make_node("TopK", ["non_bg_count", "top5_i64"],
                         ["top_colors_0", "top_colors_1"], axis=0, largest=1, sorted=0),
        helper.make_node("Cast", ["top_colors_0"], ["present_bool"], to=TensorProto.BOOL),
        helper.make_node("Einsum", ["input", "x_coords_f32"], ["row_sum_all"],
                         equation="nchw,h->c"),
        helper.make_node("Einsum", ["input", "x_sq_f32"], ["row_sq_sum_all"],
                         equation="nchw,h->c"),
        helper.make_node("Einsum", ["input", "x_coords_f32"], ["col_sum_all"],
                         equation="nchw,w->c"),
        helper.make_node("Einsum", ["input", "x_sq_f32"], ["col_sq_sum_all"],
                         equation="nchw,w->c"),
    ]
    for src, dst in (("row_sum_all", "row_sum"), ("row_sq_sum_all", "row_sq_sum"),
                     ("col_sum_all", "col_sum"), ("col_sq_sum_all", "col_sq_sum")):
        prefix.append(helper.make_node("Gather", [src, "top_colors_1"], [dst], axis=0))
    prefix += [
        helper.make_node("Mul", ["top_colors_0", "row_sq_sum"], ["row_var_a"]),
        helper.make_node("Mul", ["row_sum", "row_sum"], ["row_var_b"]),
        helper.make_node("Sub", ["row_var_a", "row_var_b"], ["row_var"]),
        helper.make_node("Mul", ["top_colors_0", "col_sq_sum"], ["col_var_a"]),
        helper.make_node("Mul", ["col_sum", "col_sum"], ["col_var_b"]),
        helper.make_node("Sub", ["col_var_a", "col_var_b"], ["col_var"]),
        helper.make_node("Max", ["row_var", "col_var"], ["max_var_f32"]),
        helper.make_node("Cast", ["top_colors_0"], ["selected_count_i32"],
                         to=TensorProto.INT32),
        helper.make_node("Cast", ["max_var_f32"], ["max_var_i32"],
                         to=TensorProto.INT32),
        helper.make_node("Mul", ["selected_count_i32", "max_var_i32"], ["count_var_i32"]),
        helper.make_node("Mul", ["selected_count_i32", "full_hash_n"], ["hash_n"]),
        helper.make_node("Mul", ["max_var_i32", "full_hash_v"], ["hash_v"]),
        helper.make_node("Mul", ["count_var_i32", "full_hash_nv"], ["hash_nv"]),
        helper.make_node("Add", ["hash_n", "hash_v"], ["hash_partial"]),
        helper.make_node("Add", ["hash_partial", "hash_nv"], ["hash_raw"]),
        helper.make_node("Mod", ["hash_raw", "full_hash_mod"], ["hash_idx"]),
        helper.make_node("Gather", ["full_hash_lut", "hash_idx"], ["code_pre"], axis=0),
        helper.make_node("Where", ["present_bool", "code_pre", "zero_u8"], ["code_u8"]),
    ]

    lut = np.zeros(MOD, np.uint8)
    for (n, variance), code in legal_keys().items():
        idx = (A_N * n + A_V * variance + A_NV * n * variance) % MOD
        assert lut[idx] in (0, code), (idx, lut[idx], code)
        lut[idx] = code
    g.initializer.extend([
        numpy_helper.from_array(np.asarray(A_N, np.int32), "full_hash_n"),
        numpy_helper.from_array(np.asarray(A_V, np.int32), "full_hash_v"),
        numpy_helper.from_array(np.asarray(A_NV, np.int32), "full_hash_nv"),
        numpy_helper.from_array(np.asarray(MOD, np.int32), "full_hash_mod"),
        numpy_helper.from_array(lut, "full_hash_lut"),
    ])
    del g.node[:]
    g.node.extend(prefix + tail)
    used = {x for n in g.node for x in n.input}
    for init in list(g.initializer):
        if init.name not in used:
            g.initializer.remove(init)
    del g.value_info[:]
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    # Dynamic Slice bounds are known by construction and need concrete scorer shapes.
    fixed = {"packed_grid": (TensorProto.INT32, [11, 11]),
             "color_grid": (TensorProto.UINT8, [11, 11]),
             "padded_color": (TensorProto.UINT8, [30, 30])}
    keep = [v for v in m.graph.value_info if v.name not in fixed]
    del m.graph.value_info[:]; m.graph.value_info.extend(keep)
    m.graph.value_info.extend(helper.make_tensor_value_info(k, t, s)
                              for k, (t, s) in fixed.items())
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
