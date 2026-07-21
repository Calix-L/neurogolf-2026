#!/usr/bin/env python3
"""Keep task174's binary geometry pipeline in UINT8 instead of FLOAT16."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v204_pool" / "task174.onnx"
OUTPUT = Path(__file__).with_name("task174_u8_geometry.onnx")


def set_cast_type(node, dtype: int) -> None:
    assert node.op_type == "Cast"
    for attr in node.attribute:
        if attr.name == "to":
            attr.i = dtype
            return
    raise AssertionError("Cast has no to attribute")


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    nodes = {node.output[0]: node for node in graph.node}

    # P3b and Refb are binary.  All reductions/multiplications before the final
    # integer bbox calculation remain within 0..100, so UINT8 is exact.
    set_cast_type(nodes["M16"], TensorProto.UINT8)
    set_cast_type(nodes["Ref"], TensorProto.UINT8)

    # ReduceSum does not admit UINT8 in opset 17.  A 10x10 all-ones quantized
    # convolution computes the same per-candidate population count exactly.
    replacement_nodes = []
    for node in graph.node:
        if node.output and node.output[0] == "count":
            replacement_nodes.extend(
                [
                    helper.make_node(
                        "QLinearConv",
                        [
                            "M16",
                            "geom_qscale",
                            "geom_qzero",
                            "geom_count_w",
                            "geom_qscale",
                            "geom_qzero",
                            "geom_qscale",
                            "geom_qzero",
                        ],
                        ["count4"],
                    ),
                    helper.make_node("Reshape", ["count4", "sh31"], ["count"]),
                ]
            )
        else:
            replacement_nodes.append(node)
    del graph.node[:]
    graph.node.extend(replacement_nodes)

    replacements = {
        "xidxf": np.arange(10, dtype=np.uint8),
        "xrevf": np.arange(9, -1, -1, dtype=np.uint8),
    }
    inits = []
    for init in graph.initializer:
        if init.name == "axes23":
            continue
        if init.name in replacements:
            inits.append(numpy_helper.from_array(replacements[init.name], init.name))
        else:
            inits.append(init)
    inits.extend(
        [
            numpy_helper.from_array(np.array(1.0, dtype=np.float32), "geom_qscale"),
            numpy_helper.from_array(np.array(0, dtype=np.uint8), "geom_qzero"),
            numpy_helper.from_array(np.ones((1, 1, 10, 10), dtype=np.uint8), "geom_count_w"),
        ]
    )
    del graph.initializer[:]
    graph.initializer.extend(inits)

    del graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
