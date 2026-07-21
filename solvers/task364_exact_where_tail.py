#!/usr/bin/env python3
"""Exact task364 tail fusion using a boolean green mask and Where."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task364.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_exact_where_tail.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    init = {item.name: item for item in model.graph.initializer}
    lut = numpy_helper.to_array(init["K"]).copy()
    expected = np.array([2, 5, 17, 99, 99, 99, 9, 99, 99, 99], np.uint8).reshape(10, 1, 1)
    if not np.array_equal(lut, expected):
        raise RuntimeError("unexpected output LUT")
    lut[[1, 2, 6], 0, 0] = [4, 16, 8]
    init["K"].CopyFrom(numpy_helper.from_array(lut, "K"))

    one = helper.make_tensor("one", TensorProto.UINT8, [], [1])
    zero = helper.make_tensor("zero", TensorProto.UINT8, [], [0])
    model.graph.initializer.extend([one, zero])
    model.graph.initializer.remove(init["twou"])

    nodes = []
    for node in model.graph.node:
        if node.op_type == "Mod" and list(node.input) == ["Fu", "twou"]:
            nodes.append(helper.make_node("Equal", ["Fu", "one"], ["Gu"]))
            continue
        if node.op_type == "Mul" and "Gu" in node.input:
            other = node.input[0] if node.input[1] == "Gu" else node.input[1]
            if list(node.output) == ["SE5"]:
                nodes.append(helper.make_node("Where", ["Gu", "PE5", "Fu"], ["v1"]))
            else:
                nodes.append(helper.make_node("Where", ["Gu", other, "zero"], list(node.output)))
            continue
        if node.op_type == "Add" and list(node.output) == ["v1"]:
            continue
        nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
