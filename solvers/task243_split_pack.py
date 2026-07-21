"""Strictly equivalent front-end compaction of the v170 task243 bitset solver."""

from pathlib import Path
import re

import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "tmp_v170_batch_safe" / "task243.onnx"
OUT = HERE / "task243_split_pack.onnx"


def main() -> None:
    model = onnx.load(SRC)
    initializers = {item.name: item for item in model.graph.initializer}
    weights = numpy_helper.to_array(initializers["pack_w"])

    # Two scalar-channel convolutions have the same parameter count as the
    # original two-channel convolution.  They avoid the 2-channel Cast and the
    # two channel Gather outputs, reducing charged memory by 144 bytes.
    pack_allowed_w = numpy_helper.from_array(weights[0:1].copy(), "pack_allowed_w")
    pack_seed_w = numpy_helper.from_array(weights[1:2].copy(), "pack_seed_w")
    conv_attrs = {
        "kernel_shape": [1, 18],
        "strides": [1, 18],
        "pads": [0, 0, -12, 0],
    }

    a_names = [f"a{row}_{6 + 3 * row}" for row in range(18)]
    ar_names = [f"ar{row}_{7 + 3 * row}" for row in range(18)]
    s_names = [f"s{row}_{8 + 3 * row}" for row in range(18)]
    front = [
        helper.make_node("Conv", ["input", "pack_allowed_w"], ["pack_allowed_f"], **conv_attrs),
        helper.make_node("Cast", ["pack_allowed_f"], ["allowed_2"], to=TensorProto.UINT32),
        helper.make_node("Conv", ["input", "pack_seed_w"], ["pack_seed_f"], **conv_attrs),
        helper.make_node("Cast", ["pack_seed_f"], ["seed_3"], to=TensorProto.UINT32),
        helper.make_node("Split", ["allowed_2"], a_names, axis=2, num_outputs=18),
        helper.make_node("Split", ["seed_3"], s_names, axis=2, num_outputs=18),
    ]
    for row, (a_name, ar_name) in enumerate(zip(a_names, ar_names)):
        shifted = f"ar_shift_{row}"
        front.append(helper.make_node("BitShift", [a_name, "sh1"], [shifted], direction="RIGHT"))
        front.append(helper.make_node("BitwiseAnd", [a_name, shifted], [ar_name]))

    # Nodes 0..59 are exactly the old pack/cast/gather front-end.
    nodes = front + list(model.graph.node[60:])

    # At the no-neighbour edge of each raster pass, the saved state is already
    # a subset of that row's allowed bits.  Remove only those five identity
    # masks; merged vertical states continue to retain their mandatory mask.
    aliases = {}
    kept = []
    for node in nodes:
        out = node.output[0] if node.output else ""
        is_edge_identity = (
            node.op_type == "BitwiseAnd"
            and re.fullmatch(r"g\d+_\d+", out) is not None
            and not node.input[0].startswith(("fm", "bm"))
        )
        if is_edge_identity:
            aliases[out] = node.input[0]
        else:
            kept.append(node)
    for node in kept:
        for index, name in enumerate(node.input):
            while name in aliases:
                name = aliases[name]
            node.input[index] = name

    # Casting a UINT8 bit-test to BOOL is exactly its nonzero predicate and
    # removes the otherwise single-use zero initializer.
    rewritten = []
    for node in kept:
        if node.op_type == "Greater" and list(node.input)[1:] == ["zero_u8"]:
            rewritten.append(helper.make_node("Cast", [node.input[0]], list(node.output), to=TensorProto.BOOL))
        elif node.op_type == "BitShift" and list(node.input) == ["board_1159", "sh16"]:
            # (board >> 8) >> 8 is exactly board >> 16 for UINT32 and reuses
            # both the existing mid-word tensor and its scalar shift constant.
            copy = onnx.NodeProto()
            copy.CopyFrom(node)
            copy.input[0] = "mid_word_1163"
            copy.input[1] = "sh8"
            rewritten.append(copy)
        else:
            rewritten.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rewritten)
    del model.graph.initializer[:]
    used = {name for node in rewritten for name in node.input if name}
    model.graph.initializer.extend(
        [
            item
            for name, item in initializers.items()
            if name in used and name != "pack_w"
        ]
        + [pack_allowed_w, pack_seed_w]
    )
    del model.graph.value_info[:]

    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
