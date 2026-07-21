#!/usr/bin/env python3
"""Compute task133 any-hit and selected directions in compact integer types."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task133_i8_selected_geometry.onnx"
OUTPUT = Path(__file__).resolve().parent / "task133_u8_selected_directions.onnx"


def direction_nodes(target: str) -> list[onnx.NodeProto]:
    if target == "mrs":
        negative_index, positive_index = "obj_idx0", "ax1u"
    else:
        negative_index, positive_index = "ax2", "ax3"
    return [
        helper.make_node(
            "Gather", ["selected_hit_u8", negative_index],
            [target + "_negative_u8_4d"], axis=3
        ),
        helper.make_node(
            "Gather", ["selected_hit_u8", positive_index],
            [target + "_positive_u8_4d"], axis=3
        ),
        helper.make_node(
            "Cast", [target + "_negative_u8_4d"],
            [target + "_negative_i8_4d"], to=TensorProto.INT8
        ),
        helper.make_node(
            "Cast", [target + "_positive_u8_4d"],
            [target + "_positive_i8_4d"], to=TensorProto.INT8
        ),
        helper.make_node(
            "Sub", [target + "_positive_i8_4d", target + "_negative_i8_4d"],
            [target + "_direction_i8_4d"]
        ),
    ]


def build() -> Path:
    model = onnx.load(SOURCE)
    nodes = []
    selected_hit_added = False
    for raw in model.graph.node:
        output = raw.output[0] if raw.output else ""
        if output == "hitf_fp16":
            nodes.append(helper.make_node("Cast", ["hit"], ["hit_u8"], to=TensorProto.UINT8))
        elif output == "anyhit_fp16":
            nodes.append(helper.make_node(
                "ReduceMax", ["hit_u8", "ax3"], ["anyhit_u8"], keepdims=1
            ))
        elif output == "anyhit":
            nodes.append(helper.make_node("Cast", ["anyhit_u8"], ["anyhit"], to=TensorProto.BOOL))
        elif output in {"sy", "sx"}:
            continue
        elif output in {"mrs_direction_f16_4d", "mcs_direction_f16_4d"}:
            if not selected_hit_added:
                nodes.append(helper.make_node(
                    "Gather", ["hit_u8", "sprite_idx"], ["selected_hit_u8"], axis=1
                ))
                selected_hit_added = True
            target = output.split("_", 1)[0]
            nodes.extend(direction_nodes(target))
        elif output in {"mrs_direction_i8_4d", "mcs_direction_i8_4d"}:
            # The integer direction chain produces this tensor directly.
            continue
        else:
            nodes.append(deepcopy(raw))
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    stale = {
        "hitf_fp16", "anyhit_fp16", "sy", "sx",
        "mrs_direction_f16_4d", "mcs_direction_f16_4d",
        "mrs_direction_i8_4d", "mcs_direction_i8_4d",
    }
    kept = [deepcopy(value) for value in model.graph.value_info if value.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model.graph.value_info.extend([
        helper.make_tensor_value_info("hit_u8", TensorProto.UINT8, [1, 10, 1, 4]),
        helper.make_tensor_value_info("anyhit_u8", TensorProto.UINT8, [1, 10, 1, 1]),
        helper.make_tensor_value_info("selected_hit_u8", TensorProto.UINT8, [1, 4, 1, 4]),
    ])
    for target in ("mrs", "mcs"):
        model.graph.value_info.extend([
            helper.make_tensor_value_info(
                target + "_" + suffix + "_u8_4d", TensorProto.UINT8, [1, 4, 1, 1]
            ) for suffix in ("negative", "positive")
        ])
        model.graph.value_info.extend([
            helper.make_tensor_value_info(
                target + "_" + suffix + "_i8_4d", TensorProto.INT8, [1, 4, 1, 1]
            ) for suffix in ("negative", "positive", "direction")
        ])

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__": print(build())
