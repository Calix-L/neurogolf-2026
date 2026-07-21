"""Task338 PoC: rectangle-interior fill using a packed row scan."""
import os
import numpy as np
import onnx
from onnx import TensorProto, helper

from bitset_row_template import add_pack_channel_rows, add_unpack_rows30, initializer


def build():
    nodes, inits = [], []
    add_pack_channel_rows(nodes, inits, input_name="input", channel=2,
                          output="red", prefix="red")

    up_idx = np.array([0, 0] + list(range(1, 29)), np.int32)
    down_idx = np.array(list(range(1, 30)) + [29], np.int32)
    inits.extend([
        initializer("up_idx", up_idx), initializer("down_idx", down_idx),
        initializer("one", np.array(1, np.uint32)),
        initializer("two", np.array(2, np.uint32)),
        initializer("four", np.array(4, np.uint32)),
        initializer("eight", np.array(8, np.uint32)),
        initializer("sixteen", np.array(16, np.uint32)),
        initializer("channel3", np.array(
            [[[[False]], [[False]], [[False]], [[True]], [[False]],
              [[False]], [[False]], [[False]], [[False]], [[False]]]], bool)),
    ])

    nodes.extend([
        helper.make_node("Gather", ["red", "up_idx"], ["red_up"], axis=2),
        helper.make_node("Gather", ["red", "down_idx"], ["red_down"], axis=2),
        helper.make_node("BitwiseOr", ["red_up", "red_down"], ["red_vert"]),
        helper.make_node("BitShift", ["red", "one"], ["red_left"], direction="LEFT"),
        helper.make_node("BitShift", ["red", "one"], ["red_right"], direction="RIGHT"),
        helper.make_node("BitwiseNot", ["red_left"], ["not_left"]),
        helper.make_node("BitwiseNot", ["red_right"], ["not_right"]),
        helper.make_node("BitwiseOr", ["not_left", "not_right"], ["side_boundary"]),
        helper.make_node("BitwiseAnd", ["red", "red_vert"], ["vertical_red0"]),
        helper.make_node("BitwiseAnd", ["vertical_red0", "side_boundary"], ["events"]),
    ])

    # Parallel prefix XOR.  After five stages each bit contains the parity of
    # every rectangle-side event at or to its left.
    prev = "events"
    for shift, name in ((1, "one"), (2, "two"), (4, "four"),
                        (8, "eight"), (16, "sixteen")):
        shifted, out = f"px_shift{shift}", f"px{shift}"
        nodes.append(helper.make_node("BitShift", [prev, name], [shifted],
                                      direction="LEFT"))
        nodes.append(helper.make_node("BitwiseXor", [prev, shifted], [out]))
        prev = out
    nodes.extend([
        helper.make_node("BitwiseNot", ["red"], ["not_red"]),
        helper.make_node("BitwiseAnd", [prev, "not_red"], ["inside_bits"]),
    ])
    add_unpack_rows30(nodes, inits, packed="inside_bits", output="inside",
                      prefix="inside")
    # The output itself is not charged as intermediate memory.
    nodes.append(helper.make_node("And", ["inside", "channel3"], ["output"]))

    graph = helper.make_graph(
        nodes, "task338_row_bitset",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    return model


if __name__ == "__main__":
    model = build()
    out = os.path.join(os.path.dirname(__file__), "task338_row_bitset.onnx")
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, out)
    print(out)
