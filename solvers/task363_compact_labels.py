#!/usr/bin/env python3
"""Compact task363 input labels and final one-hot plane construction."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v243_exact_rolling" / "task363.onnx"
OUTPUT = Path(__file__).with_name("task363_compact_labels.onnx")


def tensor(name: str, value, dtype) -> onnx.TensorProto:
    return numpy_helper.from_array(np.asarray(value, dtype=dtype), name)


def main() -> None:
    model = onnx.load(SOURCE)
    prefix = [
        helper.make_node("Conv", ["input", "label_weights"], ["label_f"],
                         pads=[0, 0, -20, -20]),
        helper.make_node("Cast", ["label_f"], ["label_u8"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["label_u8", "zero_u8_new"], ["black_b"]),
        helper.make_node("Cast", ["black_b"], ["black_u8"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["label_u8", "two_u8_new"], ["blue_b"]),
        helper.make_node("Cast", ["blue_b"], ["blue_u8"], to=TensorProto.UINT8),
    ]

    nodes = prefix
    for node in list(model.graph.node)[6:]:
        output = node.output[0]
        if output == "ncorr":
            continue
        if output == "valid2":
            nodes.extend([
                helper.make_node("Cast", ["valid_b"], ["valid_base_u8"],
                                 to=TensorProto.UINT8),
                helper.make_node("Where", ["corr", "qpaint_zero", "valid_base_u8"],
                                 ["valid16"]),
            ])
            continue
        if output == "valid16":
            continue
        if output == "out2":
            nodes.extend([
                helper.make_node("Where", ["paint_b", "two_u8_new", "label_u8"],
                                 ["output_code"]),
                helper.make_node("Equal", ["output_code", "levels6_new"], ["active"]),
            ])
            continue
        if output in {"npaint", "out0", "nb", "gray_b", "active"}:
            continue
        nodes.append(node)

    model.graph.initializer.extend([
        tensor("label_weights", np.array([0, 0, 2, 0, 0, 5, 0, 0, 0, 0])
               .reshape(1, 10, 1, 1), np.float32),
        tensor("zero_u8_new", 0, np.uint8),
        tensor("two_u8_new", 2, np.uint8),
        tensor("levels6_new", np.array([0, 7, 2, 7, 7, 5]).reshape(1, 6, 1, 1),
               np.uint8),
    ])
    used = {name for node in nodes for name in node.input}
    initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
