#!/usr/bin/env python3
"""Shrink task340's separable rendering domain from 30x30 to 20x20."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v154_task077_bitset_v2" / "task340.onnx"
OUTPUT = ROOT / "solvers_task340_compact20" / "task340.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph

    replacements = {
        "idx30": np.arange(20, dtype=np.float16).reshape(1, 20),
        "m_0": np.pad(np.ones(1, dtype=np.float16), (0, 19)).reshape(1, 20),
        "m_1": np.pad(np.array([0, 1], dtype=np.float16), (0, 18)).reshape(1, 20),
    }
    for initializer in graph.initializer:
        if initializer.name not in replacements:
            continue
        initializer.CopyFrom(
            numpy_helper.from_array(replacements[initializer.name], initializer.name)
        )

    # The four border projections are length 30 because the model input is padded.
    # Crop them before all downstream masks so every separable factor is length 20.
    crop_by_source = {}
    projection_outputs = {2: "topc", 3: "lefc", 38: "botc", 39: "rigc"}
    for index, compact_name in projection_outputs.items():
        node = graph.node[index]
        assert list(node.output) == [compact_name]
        full_name = compact_name + "_full"
        node.output[0] = full_name
        crop_by_source[index] = (
            helper.make_node(
                "Slice",
                [full_name, "crop20_s", "crop20_e", "crop20_axes"],
                [compact_name],
            )
        )

    renderer = graph.node[-1]
    assert renderer.op_type == "Einsum" and list(renderer.output) == ["output"]
    renderer.input[0] = "ch_scalar"
    renderer.output[0] = "labels20"
    for attribute in renderer.attribute:
        if attribute.name == "equation":
            attribute.s = b"bka,kr,kw->barw"
            break

    graph.initializer.extend([
        numpy_helper.from_array(np.array([0], dtype=np.int64), "crop20_s"),
        numpy_helper.from_array(np.array([20], dtype=np.int64), "crop20_e"),
        numpy_helper.from_array(np.array([1], dtype=np.int64), "crop20_axes"),
        numpy_helper.from_array(np.arange(10, dtype=np.float16).reshape(10, 1), "colors10"),
        numpy_helper.from_array(
            np.array([0, 0, 0, 0, 0, 0, 10, 10], dtype=np.int64), "pad20_pads"
        ),
        numpy_helper.from_array(np.array(np.nan, dtype=np.float16), "pad20_nan"),
        numpy_helper.from_array(np.arange(10, dtype=np.float16).reshape(1, 10, 1, 1), "colors4d"),
    ])
    # Rebuild the node order so each crop immediately follows its projection.
    original_nodes = list(graph.node)
    del graph.node[:]
    for index, node in enumerate(original_nodes):
        if node is renderer:
            graph.node.append(helper.make_node("MatMul", ["chf16", "colors10"], ["ch_scalar"]))
        graph.node.append(node)
        if index in crop_by_source:
            graph.node.append(crop_by_source[index])
    graph.node.extend([
        helper.make_node("Pad", ["labels20", "pad20_pads", "pad20_nan"], ["labels30"]),
        helper.make_node("Equal", ["labels30", "colors4d"], ["output"]),
    ])

    graph.output[0].type.tensor_type.elem_type = TensorProto.BOOL

    onnx.checker.check_model(model)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
