#!/usr/bin/env python3
"""Packed task338 with a 25-row workspace and exact run-boundary events."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
PACKED = ROOT / "solvers" / "task338_row_bitset.onnx"
BASE = ROOT / "tmp_v89" / "task338.onnx"
OUTPUT = ROOT / "solvers_agent_task338_bitset_crop25" / "task338.onnx"


def clone(proto):
    return type(proto).FromString(proto.SerializeToString())


def main() -> None:
    packed, base = onnx.load(PACKED), onnx.load(BASE)
    old = list(packed.graph.node)
    nodes = [clone(node) for node in old[:9]]
    conv = nodes[0]
    del conv.attribute[:]
    conv.attribute.extend([
        helper.make_attribute("kernel_shape", [1, 15]),
        helper.make_attribute("pads", [0, 0, -5, 0]),
        helper.make_attribute("strides", [1, 15]),
    ])

    # red boundary = red AND NOT((red<<1) AND (red>>1)); intersect it
    # with vertical red support to retain precisely the two side events.
    nodes.extend([
        helper.make_node("BitShift", ["red", "one"], ["red_left"], direction="LEFT"),
        helper.make_node("BitShift", ["red", "one"], ["red_right"], direction="RIGHT"),
        helper.make_node("BitwiseAnd", ["red_left", "red_right"], ["red_inner"]),
        helper.make_node("BitwiseNot", ["red_inner"], ["red_boundary"]),
        helper.make_node("BitwiseAnd", ["red", "red_vert"], ["vertical_red0"]),
        helper.make_node("BitwiseAnd", ["vertical_red0", "red_boundary"], ["events"]),
    ])
    suffix = [clone(node) for node in old[16:43]]
    suffix[-1].output[0] = "inside25"
    nodes.extend(suffix)
    nodes.extend([
        helper.make_node("Pad", ["inside25", "inside_pad"], ["inside"]),
        helper.make_node("Cast", ["inside"], ["fill_u8"], to=TensorProto.UINT8),
    ])
    nodes.extend(clone(node) for node in base.graph.node[8:25])
    nodes.extend([
        helper.make_node("Max", ["fill_u8", "row_oog", "col_oog"], ["rcode"]),
        helper.make_node("Equal", ["rcode", "iota10"], ["output"]),
    ])

    used = {name for node in nodes for name in node.input}
    inits, seen = [], set()
    for source in (packed, base):
        for item in source.graph.initializer:
            if item.name in used and item.name not in seen:
                value = clone(item)
                if item.name == "up_idx":
                    value = numpy_helper.from_array(np.asarray([0, 0] + list(range(1, 24)), np.int32), "up_idx")
                elif item.name == "down_idx":
                    value = numpy_helper.from_array(np.asarray(list(range(1, 25)) + [24], np.int32), "down_idx")
                inits.append(value)
                seen.add(item.name)
    inits.append(numpy_helper.from_array(np.asarray([0, 0, 0, 0, 0, 0, 5, 0], np.int64), "inside_pad"))

    graph = helper.make_graph(
        nodes, "task338_bitset_crop25",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
