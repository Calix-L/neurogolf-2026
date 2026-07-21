#!/usr/bin/env python3
"""Narrow task328's exact scalar moment algebra to INT16."""

from pathlib import Path
import onnx
from onnx import TensorProto, helper

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task328_corner_moments.onnx"
OUTPUT = HERE / "task328_corner_moments_i16.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    assert old[8].output[0] == "cm_last" and old[21].output[0] == "BR_ca"
    narrow = []
    for name in ("A", "R", "C", "RC"):
        narrow.append(helper.make_node("Cast", [f"cm_{name}"], [f"cm_{name}_i16"], to=TensorProto.INT16))
    narrow.extend([
        helper.make_node("Cast", ["last_u8"], ["cm_last_i16"], to=TensorProto.INT16),
        helper.make_node("Mul", ["cm_last_i16", "cm_last_i16"], ["cm_last_sq_i16"]),
        helper.make_node("Div", ["cm_R_i16", "cm_last_i16"], ["cm_Rn_i16"]),
        helper.make_node("Div", ["cm_C_i16", "cm_last_i16"], ["cm_Cn_i16"]),
        helper.make_node("Div", ["cm_RC_i16", "cm_last_sq_i16"], ["cm_BR_i16"]),
        helper.make_node("Sub", ["cm_Rn_i16", "cm_BR_i16"], ["cm_BL_i16"]),
        helper.make_node("Sub", ["cm_Cn_i16", "cm_BR_i16"], ["cm_TR_i16"]),
        helper.make_node("Sub", ["cm_A_i16", "cm_Rn_i16"], ["cm_TL0_i16"]),
        helper.make_node("Sub", ["cm_TL0_i16", "cm_Cn_i16"], ["cm_TL1_i16"]),
        helper.make_node("Add", ["cm_TL1_i16", "cm_BR_i16"], ["cm_TL_i16"]),
        helper.make_node("Cast", ["cm_TL_i16"], ["TL_ca"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["cm_TR_i16"], ["TR_ca"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["cm_BL_i16"], ["BL_ca"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["cm_BR_i16"], ["BR_ca"], to=TensorProto.UINT8),
    ])
    del model.graph.node[:]
    model.graph.node.extend(old[:8] + narrow + old[22:])
    used = {name for node in model.graph.node for name in node.input}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
