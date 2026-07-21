#!/usr/bin/env python3
"""Narrow task219's final clipped scatter rows before concatenation."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task219_post_v204" / "task219_reverse_argmax.onnx"
OUTPUT = Path(__file__).resolve().parent / "task219_reverse_argmax_i8idx.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    narrow = {}
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out.endswith("_rows_clip"):
            narrow[out] = out + "_i8"

    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        nodes.append(deepcopy(node))
        if out in narrow:
            nodes.append(helper.make_node("Cast", [out], [narrow[out]], to=TensorProto.INT8))
        if out.endswith("_indices__pre_widen"):
            source = node.input[0]
            nodes[-1].input[0] = narrow[source]

    concat = next(n for n in nodes if n.output and n.output[0] == "all_scatter_indices_i32")
    concat.output[0] = "all_scatter_indices_i8"
    cast = next(n for n in nodes if n.output and n.output[0] == "all_scatter_indices")
    cast.input[0] = "all_scatter_indices_i8"

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    fixed_3x10 = {
        "squ_215", "gat_227_updates_clip",
        "squ_367", "squ_367_m", "gat_379_updates_clip",
        "squ_519", "squ_519_m", "gat_531_updates_clip",
        "squ_291", "squ_291_m", "squ_443_m",
        "gat_303_updates_clip", "gat_455_updates_clip",
    }
    for value in model.graph.value_info:
        if value.name not in fixed_3x10:
            continue
        shape = value.type.tensor_type.shape
        del shape.dim[:]
        shape.dim.add().dim_value = 3
        shape.dim.add().dim_value = 10
    for value in model.graph.value_info:
        if value.name == "all_scatter_updates":
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            shape.dim.add().dim_value = 15
            shape.dim.add().dim_value = 10
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
