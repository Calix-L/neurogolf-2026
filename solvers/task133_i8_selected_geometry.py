#!/usr/bin/env python3
"""Evaluate task133's selected coordinate geometry exactly in INT8."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task133_deeper" / "task133_selected_geometry.onnx"
OUTPUT = Path(__file__).resolve().parent / "task133_i8_selected_geometry.onnx"


def build() -> Path:
    model = onnx.load(SOURCE)
    nodes = []
    for raw in model.graph.node:
        output = raw.output[0] if raw.output else ""
        if output in {"wy", "wx"}:
            nodes.append(helper.make_node("Cast", [raw.input[0]], [output], to=TensorProto.INT8))
        elif output in {"dym1", "dxm1"}:
            nodes.append(helper.make_node("Sub", [raw.input[0], "one_i8"], [output]))
        elif output in {"mrs_base_f16_4d", "mcs_base_f16_4d"}:
            nodes.append(deepcopy(raw))
            target = output.split("_", 1)[0]
            nodes.append(helper.make_node(
                "Cast", [output], [target + "_base_i8_4d"], to=TensorProto.INT8
            ))
        elif output in {"mrs_direction_f16_4d", "mcs_direction_f16_4d"}:
            nodes.append(deepcopy(raw))
            target = output.split("_", 1)[0]
            nodes.append(helper.make_node(
                "Cast", [output], [target + "_direction_i8_4d"], to=TensorProto.INT8
            ))
        elif output in {"mrs_factor_f16_4d", "mcs_factor_f16_4d"}:
            target = output.split("_", 1)[0]
            displacement = "dym1" if target == "mrs" else "dxm1"
            nodes.append(helper.make_node(
                "Sub", [target + "_direction_i8_4d", displacement],
                [target + "_factor_i8_4d"]
            ))
        elif output in {"mrs_offset_f16_4d", "mcs_offset_f16_4d"}:
            target = output.split("_", 1)[0]
            nodes.append(helper.make_node(
                "Mul", ["Hs_i8_4d", target + "_factor_i8_4d"],
                [target + "_offset_i8_4d"]
            ))
        elif output in {"mrs_norm_f16_4d", "mcs_norm_f16_4d"}:
            target = output.split("_", 1)[0]
            nodes.append(helper.make_node(
                "Add", [target + "_base_i8_4d", target + "_offset_i8_4d"],
                [target + "_norm_i8_4d"]
            ))
        elif output in {"mrs_f16_4d", "mcs_f16_4d"}:
            target = output.split("_", 1)[0]
            nodes.append(helper.make_node(
                "Clip", [target + "_norm_i8_4d", "c0_i8", "c29_i8"],
                [target + "_i8_4d"]
            ))
        elif output in {"mrs_i8_4d", "mcs_i8_4d"}:
            # The preceding INT8 Clip now produces this tensor directly.
            continue
        else:
            nodes.append(deepcopy(raw))
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(0, dtype=np.int8), "c0_i8"),
        numpy_helper.from_array(np.asarray(29, dtype=np.int8), "c29_i8"),
    ])

    stale = {
        name for target in ("mrs", "mcs") for name in (
            target + "_factor_f16_4d", target + "_offset_f16_4d",
            target + "_norm_f16_4d", target + "_f16_4d",
            target + "_i8_4d",
        )
    }
    stale |= {"wy", "wx", "dym1", "dxm1"}
    kept = [deepcopy(value) for value in model.graph.value_info if value.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model.graph.value_info.extend([
        helper.make_tensor_value_info(name, TensorProto.INT8, [])
        for name in ("wy", "wx", "dym1", "dxm1")
    ])
    for target in ("mrs", "mcs"):
        for suffix in (
            "base_i8_4d", "direction_i8_4d", "factor_i8_4d",
            "offset_i8_4d", "norm_i8_4d", "i8_4d",
        ):
            model.graph.value_info.append(helper.make_tensor_value_info(
                target + "_" + suffix, TensorProto.INT8, [1, 4, 1, 1]
            ))

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__": print(build())
