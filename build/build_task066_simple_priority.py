#!/usr/bin/env python3
"""Repair task066 with a compact scored turn priority and one-hot turn."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "external" / "neurogolf7300" / "submission7300+" / "task066.onnx"
OUT_DIR = ROOT / "solvers_agent_task066_repair"
OUT = OUT_DIR / "task066.onnx"


def main():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    assert old[66].output[0] == "valid_u8_for_argmax"
    assert old[67].op_type == "ArgMax"
    assert old[88].op_type == "Concat"

    added = [
        # UINT8 subtraction wraps on the left of c2.  Therefore diff>2 is
        # exactly (column<c2) OR (column>c2+2), the safe model's outer test.
        helper.make_node("Sub", ["cols_i", "c2_u"], ["outer_diff_u8"]),
        helper.make_node("Greater", ["outer_diff_u8", "two_u8"], ["outer_b"]),
        helper.make_node("And", ["valid_97", "outer_b"], ["priority_simple_b"]),
        helper.make_node("Cast", ["priority_simple_b"], ["priority_simple_u8"],
                         to=TensorProto.UINT8),
        helper.make_node("Add", ["valid_u8_for_argmax", "priority_simple_u8"],
                         ["turn_score_u8"]),
    ]
    old[67].input[0] = "turn_score_u8"
    selected = [
        helper.make_node("Equal", ["cols_i", "m_s"], ["selected_turn_b"]),
        helper.make_node("Cast", ["selected_turn_b"], ["selected_turn_u8"],
                         to=TensorProto.UINT8),
    ]
    old[88].input[2] = "selected_turn_u8"
    nodes = old[:67] + added + old[67:70] + selected + old[70:]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    onnx.checker.check_model(model, full_check=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
