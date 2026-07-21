#!/usr/bin/env python3
"""Narrow task133 selected-object geometry until each final Pad."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task133_gap" / "task133_safe_fusions.onnx"
OUTPUT = Path(__file__).resolve().parent / "task133_narrow_pad_coords.onnx"


def build() -> Path:
    model = onnx.load(SOURCE)
    nodes: list[onnx.NodeProto] = []
    for raw in model.graph.node:
        output = raw.output[0] if raw.output else ""
        if output == "anyhit":
            nodes.append(helper.make_node("Cast", ["anyhit_fp16"], ["anyhit"], to=TensorProto.BOOL))
        elif output == "shp0":
            nodes.append(helper.make_node("And", ["eqhw", "anyhit"], ["shp0"]))
        elif output == "scode":
            nodes.append(helper.make_node("Where", ["shp0", "cds", "qzp"], ["scode"]))
        elif output in {"oneshp", "pb0"}:
            continue
        elif output == "pbm":
            nodes.extend([
                helper.make_node("Or", ["shp0", "mb"], ["pb_blocked"]),
                helper.make_node("Where", ["pb_blocked", "qzp", "nz"], ["pbm"]),
            ])
        elif output in {"Hs_clip", "Hs_i"}:
            continue
        elif output == "scale_idx":
            nodes.append(helper.make_node("Sub", ["Hs_i", "one_i8"], ["scale_idx"]))
        elif output.endswith("_si") and output[0] == "o":
            copied = deepcopy(raw)
            narrow_output = output + "_i8"
            copied.output[0] = narrow_output
            nodes.extend([
                copied,
                helper.make_node("Cast", [narrow_output], [output], to=TensorProto.INT32),
            ])
        elif output in {"mrs", "mcs"}:
            continue
        elif output in {"bots", "rights"}:
            continue
        elif output.endswith("_bot") and output[0] == "o":
            top = output.replace("_bot", "_top")
            nodes.append(helper.make_node("Sub", ["eighteen_i8", top], [output]))
        elif output.endswith("_right") and output[0] == "o":
            left = output.replace("_right", "_left")
            nodes.append(helper.make_node("Sub", ["eighteen_i8", left], [output]))
        elif output in {"H10", "mr10", "mc10"}:
            continue
        elif output == "Hs":
            nodes.extend([
                helper.make_node("Gather", ["H", "sprite_idx"], ["Hs_f16_4d"], axis=1),
                helper.make_node("Cast", ["Hs_f16_4d"], ["Hs_i8_4d"], to=TensorProto.INT8),
                helper.make_node("Min", ["Hs_i8_4d", "four_i8"], ["Hs_clip_i8_4d"]),
                helper.make_node("Reshape", ["Hs_clip_i8_4d", "topk4"], ["Hs_i"]),
            ])
        elif output in {"mrs_f", "mcs_f"}:
            target = "mrs" if output == "mrs_f" else "mcs"
            source = "mr_clip" if output == "mrs_f" else "mc"
            nodes.extend([
                helper.make_node("Gather", [source, "sprite_idx"], [target + "_f16_4d"], axis=1),
                helper.make_node("Cast", [target + "_f16_4d"], [target + "_i8_4d"], to=TensorProto.INT8),
                helper.make_node("Reshape", [target + "_i8_4d", "topk4"], [target]),
            ])
        elif output.endswith("_pads") and output[0] == "o":
            copied = deepcopy(raw)
            narrow_output = output + "_i8"
            copied.output[0] = narrow_output
            nodes.extend([
                copied,
                helper.make_node("Cast", [narrow_output], [output], to=TensorProto.INT64),
            ])
        else:
            nodes.append(deepcopy(raw))

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    # The old INT64 scalars become dead after the complete narrowing.
    kept_initializers = [
        deepcopy(item) for item in model.graph.initializer
        if item.name not in {"one_i64", "eighteen_i64", "one_u8"}
    ]
    kept_initializers.extend([
        numpy_helper.from_array(np.asarray(1, dtype=np.int8), "one_i8"),
        numpy_helper.from_array(np.asarray(4, dtype=np.int8), "four_i8"),
        numpy_helper.from_array(np.asarray(18, dtype=np.int8), "eighteen_i8"),
    ])
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)

    narrowed_i8 = {
        "Hs_i", "scale_idx", "mrs", "mcs",
        *(f"o{index}_{field}" for index in range(4)
          for field in ("top", "left", "bot", "right")),
    }
    for value in model.graph.value_info:
        if value.name in {"anyhit", "shp0"}:
            value.type.tensor_type.elem_type = TensorProto.BOOL
        elif value.name in narrowed_i8:
            value.type.tensor_type.elem_type = TensorProto.INT8
        elif value.name in {f"o{index}_si" for index in range(4)}:
            value.type.tensor_type.elem_type = TensorProto.INT32
    kept_values = [deepcopy(value) for value in model.graph.value_info
                   if value.name not in {
                       "bots", "rights", "H10", "mr10", "mc10",
                       "Hs", "Hs_clip", "mrs_f", "mcs_f",
                       "oneshp", "pb0",
                   }]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_values)
    model.graph.value_info.extend([
        helper.make_tensor_value_info(f"o{index}_pads_i8", TensorProto.INT8, [4])
        for index in range(4)
    ])
    model.graph.value_info.extend([
        helper.make_tensor_value_info(f"o{index}_si_i8", TensorProto.INT8, [1])
        for index in range(4)
    ])
    model.graph.value_info.extend([
        helper.make_tensor_value_info(name, TensorProto.FLOAT16, [1, 4, 1, 1])
        for name in ("Hs_f16_4d", "mrs_f16_4d", "mcs_f16_4d")
    ])
    model.graph.value_info.extend([
        helper.make_tensor_value_info(name, TensorProto.INT8, [1, 4, 1, 1])
        for name in ("Hs_i8_4d", "Hs_clip_i8_4d", "mrs_i8_4d", "mcs_i8_4d")
    ])
    model.graph.value_info.extend([
        helper.make_tensor_value_info("pb_blocked", TensorProto.BOOL, [1, 10, 1, 1])
    ])

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
