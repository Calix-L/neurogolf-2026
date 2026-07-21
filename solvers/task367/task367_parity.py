#!/usr/bin/env python3
"""Packed-row parity candidate for task367 gray rectangle interiors."""

from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))
from bitset_row_template import add_pack_channel_rows, add_unpack_rows30, initializer


def build():
    nodes, inits = [], []
    add_pack_channel_rows(nodes, inits, input_name="input", channel=5,
                          output="gray", prefix="gray")
    up = np.array([0, 0] + list(range(1, 29)), np.int32)
    down = np.array(list(range(1, 30)) + [29], np.int32)
    inits.extend([
        initializer("up", up), initializer("down", down),
        *[initializer(f"s{s}", np.array(s, np.uint32)) for s in (1, 2, 4, 8, 16)],
        initializer("four", np.eye(10, dtype=np.float32)[4].reshape(1, 10, 1, 1)),
    ])
    nodes.extend([
        helper.make_node("Gather", ["gray", "up"], ["gu"], axis=2),
        helper.make_node("Gather", ["gray", "down"], ["gd"], axis=2),
        helper.make_node("BitwiseOr", ["gu", "gd"], ["gv"]),
        helper.make_node("BitShift", ["gray", "s1"], ["gl"], direction="LEFT"),
        helper.make_node("BitShift", ["gray", "s1"], ["gr"], direction="RIGHT"),
        helper.make_node("BitwiseNot", ["gl"], ["nl"]),
        helper.make_node("BitwiseNot", ["gr"], ["nr"]),
        helper.make_node("BitwiseOr", ["nl", "nr"], ["side"]),
        helper.make_node("BitwiseAnd", ["gray", "gv"], ["gvert"]),
        helper.make_node("BitwiseAnd", ["gvert", "side"], ["events"]),
    ])
    prev = "events"
    for s in (1, 2, 4, 8, 16):
        shifted, out = f"x{s}", f"p{s}"
        nodes.append(helper.make_node("BitShift", [prev, f"s{s}"], [shifted], direction="LEFT"))
        nodes.append(helper.make_node("BitwiseXor", [prev, shifted], [out]))
        prev = out
    nodes.extend([
        helper.make_node("BitwiseNot", ["gray"], ["ng"]),
        helper.make_node("BitwiseAnd", [prev, "ng"], ["inside_bits"]),
    ])
    add_unpack_rows30(nodes, inits, packed="inside_bits", output="inside", prefix="inside")
    nodes.append(helper.make_node("Where", ["inside", "four", "input"], ["output"]))
    graph = helper.make_graph(nodes, "task367_parity",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1,10,30,30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1,10,30,30])], inits)
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("",18)], ir_version=8)


if __name__ == "__main__":
    out = Path(__file__).with_name("task367_parity.onnx")
    m=build(); onnx.checker.check_model(m, full_check=True); onnx.save(m,out); print(out)
