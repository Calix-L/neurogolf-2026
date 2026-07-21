#!/usr/bin/env python3
"""Delay task133 coordinate normalization until after the top-4 selection."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task133_deep" / "task133_narrow_pad_coords.onnx"
OUTPUT = Path(__file__).resolve().parent / "task133_selected_geometry.onnx"


def selected_coordinate_nodes(axis_name: str) -> list[onnx.NodeProto]:
    if axis_name == "row":
        base, direction, displacement, target = "topf", "sy", "dym1", "mrs"
    else:
        base, direction, displacement, target = "leftf", "sx", "dxm1", "mcs"

    return [
        helper.make_node(
            "Gather", [base, "sprite_idx"], [target + "_base_f16_4d"], axis=1
        ),
        helper.make_node(
            "Gather", [direction, "sprite_idx"], [target + "_direction_f16_4d"], axis=1
        ),
        helper.make_node(
            "Sub",
            [target + "_direction_f16_4d", displacement],
            [target + "_factor_f16_4d"],
        ),
        helper.make_node(
            "Mul", ["Hs_f16_4d", target + "_factor_f16_4d"],
            [target + "_offset_f16_4d"]
        ),
        helper.make_node(
            "Add", [target + "_base_f16_4d", target + "_offset_f16_4d"],
            [target + "_norm_f16_4d"]
        ),
        helper.make_node(
            "Clip", [target + "_norm_f16_4d", "c0", "c29"],
            [target + "_f16_4d"]
        ),
    ]


def build() -> Path:
    model = onnx.load(SOURCE)

    # These full ten-slot coordinate tensors only fed the selected-object gathers.
    removed_outputs = {
        "syH", "mr0", "sxH", "mc0",
        "drow", "mr_norm", "mr_clip",
        "dcol", "mc_norm0", "mc",
    }
    nodes: list[onnx.NodeProto] = []
    for raw in model.graph.node:
        output = raw.output[0] if raw.output else ""
        if output in removed_outputs:
            continue
        if output == "mrs_f16_4d":
            nodes.extend(selected_coordinate_nodes("row"))
            continue
        if output == "mcs_f16_4d":
            nodes.extend(selected_coordinate_nodes("col"))
            continue
        nodes.append(deepcopy(raw))

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    stale = removed_outputs | {"mrs_f16_4d", "mcs_f16_4d"}
    kept_values = [
        deepcopy(value) for value in model.graph.value_info if value.name not in stale
    ]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_values)
    for target in ("mrs", "mcs"):
        for suffix in (
            "base_f16_4d", "direction_f16_4d", "factor_f16_4d",
            "offset_f16_4d", "norm_f16_4d", "f16_4d",
        ):
            model.graph.value_info.append(
                helper.make_tensor_value_info(
                    target + "_" + suffix, TensorProto.FLOAT16, [1, 4, 1, 1]
                )
            )

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
