#!/usr/bin/env python3
"""Signed -1 sentinel with int8 color paths and arithmetic conditional writes."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task173.onnx"
OUTPUT = Path(__file__).resolve().parent / "task173_signed_no_where.onnx"


def replace(model: onnx.ModelProto, name: str, value: np.ndarray) -> None:
    item = next(x for x in model.graph.initializer if x.name == name)
    item.CopyFrom(numpy_helper.from_array(value, name))


def masked_value(condition: str, value: str, output: str) -> list[onnx.NodeProto]:
    mask = output + "_i8mask"
    return [
        helper.make_node("Cast", [condition], [mask], to=TensorProto.INT8),
        helper.make_node("Mul", [value, mask], [output]),
    ]


def main() -> None:
    model = onnx.load(SOURCE)
    init = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    replace(model, "W", np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1))
    replace(model, "sentinel_bias_173", np.array([-1.0], np.float32))
    replace(model, "cls", np.arange(10, dtype=np.int8).reshape(1, 10, 1, 1))
    replace(model, "u10", np.array(-1, dtype=np.int8))
    model.graph.initializer.extend([
        numpy_helper.from_array(np.zeros(10, np.int8), "zcolor"),
        numpy_helper.from_array(np.array(0, np.int8), "s0"),
    ])

    int8_cast_outputs = {"g4", "pcol", "sc", "souter"}
    color_where_outputs = {"proto", "supd0", "col_ph", "col_pv", "col_px"}
    nodes = []
    removed = False
    for node in model.graph.node:
        if node.op_type == "Mod" and list(node.output) == ["gf_normal"]:
            removed = True
            continue
        for i, name in enumerate(node.input):
            if name == "gf_normal":
                node.input[i] = "gf"
        if node.op_type == "Cast" and node.output[0] in int8_cast_outputs:
            next(a for a in node.attribute if a.name == "to").i = TensorProto.INT8
        if list(node.output) in (["h_nz"], ["v_nz"], ["x_nz"]):
            node.input[1] = "s0"
        if node.op_type == "ScatterElements" and node.output[0] in {"c2o", "o2c"}:
            node.input[0] = "zcolor"
        if node.op_type == "Where" and node.output[0] in color_where_outputs:
            if node.input[2] != "u0":
                raise RuntimeError(f"unexpected nonzero fallback for {node.output[0]}")
            nodes.extend(masked_value(node.input[0], node.input[1], node.output[0]))
            continue
        nodes.append(node)
    if not removed:
        raise RuntimeError("expected Mod not found")

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
