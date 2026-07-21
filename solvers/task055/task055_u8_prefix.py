#!/usr/bin/env python3
"""Replace task055 FP16 CumSum bands with an exact UINT8 prefix convolution."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v204_pool" / "task055.onnx"
OUTPUT = Path(__file__).with_name("task055_u8_prefix.onnx")


def qlinear_prefix_nodes(prefix: str, line: str, boundary: str, content: str):
    u8 = f"{prefix}lf8"
    band = f"{prefix}band8"
    tmp = f"{prefix}tmp8"
    cat = f"{prefix}cat8"
    onehot = f"{prefix}onehot"
    result = f"{prefix}R"
    return [
        helper.make_node("Cast", [boundary], [u8], to=TensorProto.UINT8),
        helper.make_node(
            "QLinearConv",
            [u8, "qscale", "qzero", "prefix_w", "qscale", "qzero", "qscale", "qzero"],
            [band],
            pads=[29, 0],
        ),
        helper.make_node("Where", [content, band, "sentinel4_u8"], [tmp]),
        helper.make_node("Where", [boundary, "three_u8", tmp], [cat]),
        helper.make_node("Equal", [cat, "arange4_u8"], [onehot]),
        helper.make_node("Cast", [onehot], [result], to=TensorProto.FLOAT16),
    ]


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph

    # Keep the two FLOAT reductions and the final color lookup; rebuild only the
    # row/column band classifiers.  A trailing zero in the 30-tap kernel makes
    # the padded convolution an exclusive prefix sum.
    old = {n.output[0]: n for n in graph.node}
    nodes = [
        old["rv"],
        old["rlb"],
        old["rcont"],
        *qlinear_prefix_nodes("r", "rv", "rlb", "rcont"),
        old["cv"],
        old["clb"],
        old["ccont"],
        *qlinear_prefix_nodes("c", "cv", "clb", "ccont"),
        old["output"],
    ]
    del graph.node[:]
    graph.node.extend(nodes)

    keep = {"sel8", "th2", "two", "T"}
    initializers = [x for x in graph.initializer if x.name in keep]
    initializers.extend(
        [
            numpy_helper.from_array(np.array(1.0, dtype=np.float32), "qscale"),
            numpy_helper.from_array(np.array(0, dtype=np.uint8), "qzero"),
            numpy_helper.from_array(
                np.array([1] * 29 + [0], dtype=np.uint8).reshape(1, 1, 30),
                "prefix_w",
            ),
            numpy_helper.from_array(np.arange(4, dtype=np.uint8).reshape(1, 4, 1), "arange4_u8"),
            numpy_helper.from_array(np.array(4, dtype=np.uint8), "sentinel4_u8"),
            numpy_helper.from_array(np.array(3, dtype=np.uint8), "three_u8"),
        ]
    )
    del graph.initializer[:]
    graph.initializer.extend(initializers)

    del graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
