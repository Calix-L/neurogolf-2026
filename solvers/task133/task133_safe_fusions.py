#!/usr/bin/env python3
"""Apply strict algebraic and identity fusions to the task133 v228 graph."""

from copy import deepcopy
from pathlib import Path

import onnx
import numpy as np
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v228_exact_parallel" / "task133.onnx"
OUTPUT = Path(__file__).resolve().parent / "task133_safe_fusions.onnx"


def build() -> Path:
    model = onnx.load(SOURCE)
    rebuilt: list[onnx.NodeProto] = []

    for raw in model.graph.node:
        output = raw.output[0] if raw.output else ""

        # Keep the population count in FLOAT32 for its threshold.  Casting the
        # 10 scalars to FP16 only to compare with 0.5 is redundant.
        if output == "counth":
            continue
        if output == "cnt0":
            rebuilt.append(helper.make_node("Greater", ["count", "half_f32"], ["cnt0"]))
            continue

        # mb is BOOL.  Casting it to 0/1 UINT8, multiplying by cds, and
        # separately forming 1-mf are exactly two selections.
        if output in {"mf", "onemmf"}:
            continue
        if output == "mcds":
            rebuilt.append(helper.make_node("Where", ["mb", "cds", "qzp"], ["mcds"]))
            continue
        if output == "pbm":
            rebuilt.append(helper.make_node("Where", ["mb", "qzp", "pb0"], ["pbm"]))
            continue

        # Both quantized sums already produce UINT8.  UINT8 -> FP16 -> UINT8
        # is an exact identity, so downstream consumers can use the sum output.
        if output in {"Mcode", "Mcode_u8", "Pcode", "Pcode_u8"}:
            continue

        # hit is needed in FP16 by both coordinate contractions.  ReduceMax in
        # FP16 and cast only its 10-value reduction back to UINT8, instead of
        # first materializing all 40 hit values in UINT8.
        if output == "hitf":
            rebuilt.append(helper.make_node("Cast", ["hit"], ["hitf_fp16"], to=TensorProto.FLOAT16))
            continue
        if output == "anyhit":
            rebuilt.extend([
                helper.make_node("ReduceMax", ["hitf_fp16", "ax3"], ["anyhit_fp16"], keepdims=1),
                helper.make_node("Cast", ["anyhit_fp16"], ["anyhit"], to=TensorProto.UINT8),
            ])
            continue
        if output == "hitf_fp16":
            continue

        # pos is in [0,15].  Do its quotient and remainder in UINT8, then cast
        # only the two final coordinates to FP16.
        if output == "posf":
            rebuilt.append(helper.make_node("Cast", ["pos"], ["posu"], to=TensorProto.UINT8))
            continue
        if output == "wy0":
            rebuilt.append(helper.make_node("Div", ["posu", "four_u8"], ["wyu"]))
            continue
        if output == "wy":
            rebuilt.append(helper.make_node("Cast", ["wyu"], ["wy"], to=TensorProto.FLOAT16))
            continue
        if output == "wy9":
            continue
        if output == "wx":
            rebuilt.extend([
                helper.make_node("Mod", ["posu", "four_u8"], ["wxu"]),
                helper.make_node("Cast", ["wxu"], ["wx"], to=TensorProto.FLOAT16),
            ])
            continue

        # H = last_argmax(rowany) - first_argmax(rowany) + 1 is always >= 1,
        # including an all-zero vector (last=29, first=0).  Therefore the lower
        # scale bound is tautological and only H <= 4 remains.
        if output == "scale_ge1":
            continue
        if output == "scale_le4":
            rebuilt.append(helper.make_node("LessOrEqual", ["H", "cN4"], ["scale_valid"]))
            continue
        if output == "scale_valid":
            continue

        node = deepcopy(raw)
        for index, name in enumerate(node.input):
            if name == "Mcode_u8":
                node.input[index] = "Mcode__qsum_u8"
            elif name == "Pcode_u8":
                node.input[index] = "Pcode__qsum_u8"
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(0.5, dtype=np.float32), "half_f32"),
        numpy_helper.from_array(np.asarray(4, dtype=np.uint8), "four_u8"),
    ])
    removed_values = {
        "mf", "onemmf", "Mcode", "Mcode_u8", "Pcode", "Pcode_u8",
        "scale_ge1", "scale_le4", "counth", "hitf",
        "posf", "wy0", "wy9",
    }
    kept_values = [deepcopy(value) for value in model.graph.value_info
                   if value.name not in removed_values]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_values)
    model.graph.value_info.extend([
        helper.make_tensor_value_info("anyhit_fp16", TensorProto.FLOAT16, [1, 10, 1, 1])
        , helper.make_tensor_value_info("posu", TensorProto.UINT8, [])
        , helper.make_tensor_value_info("wyu", TensorProto.UINT8, [])
        , helper.make_tensor_value_info("wxu", TensorProto.UINT8, [])
    ])
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
