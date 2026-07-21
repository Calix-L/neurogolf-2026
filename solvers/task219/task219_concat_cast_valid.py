#!/usr/bin/env python3
"""Batch task219 scatter-index widening and keep validity masks boolean."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task219.onnx"
OUTPUT = HERE / "task219_concat_cast_valid.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    cast_valid = {}
    cast_indices = {}
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out.endswith("_valid_u8"):
            cast_valid[out] = node.input[0]
        if out.endswith("_indices") and node.op_type == "Cast":
            cast_indices[out] = node.input[0]

    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in cast_valid or out in cast_indices:
            continue
        if out.endswith("_valid_2d") and node.op_type == "Unsqueeze":
            replacement = deepcopy(node)
            replacement.input[0] = cast_valid[node.input[0]]
            nodes.append(replacement)
            continue
        if out.endswith("_updates_clip") and node.op_type == "Mul":
            valid = next(x for x in node.input if x.endswith("_valid_2d"))
            update = next(x for x in node.input if x != valid)
            nodes.append(helper.make_node("Where", [valid, update, "zero_u8"], [out]))
            continue
        if out == "all_scatter_indices" and node.op_type == "Concat":
            narrow = [cast_indices[x] for x in node.input]
            nodes.append(helper.make_node("Concat", narrow, ["all_scatter_indices_i32"], axis=0))
            nodes.append(helper.make_node("Cast", ["all_scatter_indices_i32"], [out],
                                          to=TensorProto.INT64))
            continue
        nodes.append(deepcopy(node))

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend(
        [numpy_helper.from_array(np.asarray(0, np.uint8), "zero_u8")]
    )
    produced = {x for node in nodes for x in node.output if x}
    kept_vi = [deepcopy(x) for x in model.graph.value_info
               if x.name in produced and not x.name.endswith("_valid_2d")]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
