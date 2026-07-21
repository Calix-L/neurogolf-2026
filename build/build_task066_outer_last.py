#!/usr/bin/env python3
"""Compact task066 safe priority by checking the rightmost outer candidate."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v113" / "task066.onnx"
OUT_DIR = ROOT / "solvers_agent_task066_repair_outerlast"
OUT = OUT_DIR / "task066.onnx"


def main():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    assert old[66].output[0] == "valid_u8_for_argmax"
    assert old[82].output[0] == "bm2_go_right"

    choose = [
        # UINT8 wrap makes this exactly col<c2 OR col>c2+2.
        helper.make_node("Sub", ["cols_i", "c2_u"], ["outer_diff_u8"]),
        helper.make_node("Greater", ["outer_diff_u8", "two_u8"], ["outer_b"]),
        helper.make_node("And", ["valid_97", "outer_b"], ["outer_valid_b"]),
        helper.make_node("Cast", ["outer_valid_b"], ["outer_valid_u8"],
                         to=TensorProto.UINT8),
        helper.make_node("ReduceMax", ["outer_valid_u8"], ["outer_any_u8"],
                         keepdims=0),
        helper.make_node("Equal", ["outer_any_u8", "one_u8"], ["outer_any"]),
        helper.make_node("ArgMax", ["outer_valid_u8"], ["preferred_i64"],
                         axis=2, keepdims=0, select_last_index=1),
        helper.make_node("Cast", ["preferred_i64"], ["preferred_u"],
                         to=TensorProto.UINT8),
        helper.make_node("Squeeze", ["preferred_u"], ["preferred_s"]),
        helper.make_node("Add", ["c3_u", "one_u8"], ["c3p1_priority"]),
        helper.make_node("Greater", ["preferred_s", "c3p1_priority"],
                         ["preferred_after_c3"]),
        helper.make_node("And", ["outer_any", "preferred_after_c3"],
                         ["use_preferred"]),
        helper.make_node("ArgMax", ["valid_u8_for_argmax"], ["fallback_i64"],
                         axis=2, keepdims=0, select_last_index=0),
        helper.make_node("Cast", ["fallback_i64"], ["fallback_u"],
                         to=TensorProto.UINT8),
        helper.make_node("Squeeze", ["fallback_u"], ["fallback_s"]),
        helper.make_node("Where", ["use_preferred", "preferred_s", "fallback_s"],
                         ["m_s"]),
    ]
    # Replace the original nodes 67..81, leaving all path construction intact.
    nodes = old[:67] + choose + old[82:]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
