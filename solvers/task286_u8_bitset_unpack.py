#!/usr/bin/env python3
"""Unpack task286's 25-bit row sets through four UINT8 chunks."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v98/task286.onnx"
OUTPUT = HERE / "task286_u8_bitset_unpack.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []
    for node in model.graph.node:
        out = node.output[0]
        if out == "v4678":
            # v4677 has shape [1,1,25,1] UINT32.  Shifting before narrowing
            # exposes each byte without losing any of the 25 live bits.
            for index, shift in enumerate((0, 8, 16, 24)):
                source = "v4677"
                if shift:
                    source = f"unpack_shifted_{shift}"
                    rebuilt.append(helper.make_node(
                        "BitShift", ["v4677", f"unpack_s{shift}"], [source],
                        direction="RIGHT", name=f"unpack_shift_{shift}"))
                narrowed = f"unpack_u8_{index}"
                masked = f"unpack_masked_{index}"
                boolean = f"unpack_bool_{index}"
                rebuilt.extend([
                    helper.make_node("Cast", [source], [narrowed],
                                     to=TensorProto.UINT8,
                                     name=f"unpack_narrow_{index}"),
                    helper.make_node("BitwiseAnd", [narrowed,
                                     "unpack_bits8" if index < 3 else "unpack_bit1"],
                                     [masked], name=f"unpack_bits_{index}"),
                    helper.make_node("Cast", [masked], [boolean],
                                     to=TensorProto.BOOL,
                                     name=f"unpack_bool_cast_{index}"),
                ])
            rebuilt.append(helper.make_node(
                "Concat", [f"unpack_bool_{i}" for i in range(4)], ["v4679"],
                axis=3, name="unpack_concat"))
            continue
        if out == "v4679":
            continue
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array([8], np.uint32), "unpack_s8"),
        numpy_helper.from_array(np.array([16], np.uint32), "unpack_s16"),
        numpy_helper.from_array(np.array([24], np.uint32), "unpack_s24"),
        numpy_helper.from_array(
            np.array([[[[1, 2, 4, 8, 16, 32, 64, 128]]]], np.uint8),
            "unpack_bits8"),
        numpy_helper.from_array(np.array([[[[1]]]], np.uint8), "unpack_bit1"),
    ])
    used = {name for node in model.graph.node for name in node.input}
    kept = [tensor for tensor in model.graph.initializer if tensor.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    HERE.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
