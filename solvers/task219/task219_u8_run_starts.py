#!/usr/bin/env python3
"""Compute task219 occupied-run starts in UINT8 before FP16 CumSum."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import TensorProto, helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task219_u8labels_i8idx_fused_masks.onnx"
OUTPUT = HERE / "task219_u8starts_labels_i8idx_fused_masks.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    drop = {"sli_15", "sub_22"}
    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in drop:
            continue
        if out == "sli_19":
            replacement = deepcopy(node)
            replacement.input[0] = "squ_12"
            nodes.append(replacement)
        elif out == "con_20":
            replacement = deepcopy(node)
            replacement.input[0] = "zero_one_u8"
            nodes.extend([
                helper.make_node("Reshape", ["zero_u8", "shape_one_i64"], ["zero_one_u8"]),
                replacement,
            ])
        elif out == "mul_23":
            nodes.extend([
                helper.make_node("Mul", ["squ_12", "con_20"], ["occupied_prev"]),
                helper.make_node("Sub", ["squ_12", "occupied_prev"], ["mul_23"]),
            ])
        elif out == "cum_25":
            nodes.extend([
                helper.make_node("Cast", ["mul_23"], ["mul_23_f16"], to=TensorProto.FLOAT16),
                helper.make_node("CumSum", ["mul_23_f16", "k_13_i32"], ["cum_25"]),
            ])
        else:
            nodes.append(deepcopy(node))

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {x for node in nodes for x in node.input if x}
    kept = [deepcopy(x) for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    fixed_3x10 = {
        "squ_215", "gat_227_updates_clip", "squ_367", "gat_379_updates_clip",
        "squ_519", "gat_531_updates_clip", "squ_291", "gat_303_updates_clip",
        "gat_455_updates_clip",
    }
    for value in model.graph.value_info:
        if value.name in fixed_3x10:
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            shape.dim.add().dim_value = 3
            shape.dim.add().dim_value = 10
        elif value.name == "all_scatter_updates":
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            shape.dim.add().dim_value = 15
            shape.dim.add().dim_value = 10
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
