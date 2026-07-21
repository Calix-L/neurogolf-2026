#!/usr/bin/env python3
"""Recover task096 row-arm geometry from two compact row moments.

For every legal ARC-GEN object, the occupied rows are the union of a top
interval of length ``a`` and a bottom interval of length ``b``.  If ``q`` is
the number of occupied rows, ``s`` the visible span, and ``S`` the sum of the
occupied row offsets, then

    abs(2*S - q*(s-1)) = abs(b-a) * (s-q).

Consequently ``max(a,b)`` and ``min(a,b)`` can be recovered without the five
5x19 masks and two ArgMax scans used by the baseline.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v185_pool" / "task096.onnx"
OUTPUT = Path(__file__).resolve().parent / "task096_row_moment_geometry.onnx"


DROP = {
    "row_top_minus_one_vec",
    "row_ge_top",
    "row_bottom_plus_one_vec",
    "row_le_bottom",
    "row_in_span",
    "row_in_span_u8",
    "row_zero_band",
    "row_gap_exists_u8",
    "row_gap_exists",
    "row_first_gap_i64",
    "row_first_gap",
    "row_first_offset_raw",
    "row_last_gap_i64",
    "row_last_gap",
    "row_last_offset_raw",
    "row_length",
    "row_radius_base",
    "row_short_offset",
    "row_radius_num",
}


def moment_nodes() -> list[onnx.NodeProto]:
    return [
        helper.make_node(
            "QLinearMatMul",
            [
                "row_any_u8", "one_f32", "zero_u8",
                "coords19_u8", "one_f32", "zero_u8",
                "one_f32", "zero_u8",
            ],
            ["row_moment_abs"],
        ),
        helper.make_node(
            "QLinearMatMul",
            [
                "row_any_u8", "one_f32", "zero_u8",
                "ones19_u8", "one_f32", "zero_u8",
                "one_f32", "zero_u8",
            ],
            ["row_present_count"],
        ),
        helper.make_node(
            "Mul", ["row_top", "row_present_count"], ["row_top_mass"]
        ),
        helper.make_node(
            "Sub", ["row_moment_abs", "row_top_mass"], ["row_moment_rel"]
        ),
        helper.make_node(
            "Mul", ["row_moment_rel", "two_u8"], ["row_moment_twice"]
        ),
        helper.make_node(
            "Mul", ["row_present_count", "row_span_minus_one"], ["row_mid_mass"]
        ),
        helper.make_node(
            "Max", ["row_moment_twice", "row_mid_mass"], ["row_moment_high"]
        ),
        helper.make_node(
            "Min", ["row_moment_twice", "row_mid_mass"], ["row_moment_low"]
        ),
        helper.make_node(
            "Sub", ["row_moment_high", "row_moment_low"], ["row_moment_delta"]
        ),
        helper.make_node(
            "Sub", ["row_span", "row_present_count"], ["row_gap_size"]
        ),
        helper.make_node(
            "Max", ["row_gap_size", "one_u8"], ["row_gap_denom"]
        ),
        helper.make_node(
            "Div", ["row_moment_delta", "row_gap_denom"], ["row_side_delta"]
        ),
        helper.make_node(
            "Add", ["row_present_count", "row_side_delta"], ["row_count_plus_delta"]
        ),
        helper.make_node(
            "Div", ["row_count_plus_delta", "two_u8"], ["row_length"]
        ),
        helper.make_node(
            "Sub", ["row_present_count", "row_length"], ["row_short_offset"]
        ),
        helper.make_node(
            "Add", ["row_span_minus_one", "row_length"], ["row_radius_base"]
        ),
        helper.make_node(
            "Sub", ["row_radius_base", "row_short_offset"], ["row_radius_num"]
        ),
        helper.make_node(
            "Cast", ["row_gap_size"], ["row_gap_exists"], to=onnx.TensorProto.BOOL
        ),
    ]


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt: list[onnx.NodeProto] = []
    inserted = False
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in DROP:
            continue
        rebuilt.append(node)
        if out == "row_span":
            rebuilt.extend(moment_nodes())
            inserted = True
    assert inserted
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.ones((19,), dtype=np.uint8), "ones19_u8")
    ])

    stale = DROP | {
        "row_moment_abs",
        "row_present_count",
        "row_top_mass",
        "row_moment_rel",
        "row_moment_twice",
        "row_mid_mass",
        "row_moment_high",
        "row_moment_low",
        "row_moment_delta",
        "row_gap_size",
        "row_gap_denom",
        "row_side_delta",
        "row_count_plus_delta",
    }
    kept = [value for value in model.graph.value_info if value.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
