#!/usr/bin/env python3
"""Recover four task328 corner labels from global color moments."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task328_corner_scalar_reuse.onnx"
OUTPUT = HERE / "task328_corner_moments.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    assert old[3].output[0] == "last_u8"
    assert old[16].output[0] == "TL_act"
    moments = [
        helper.make_node("Einsum", ["input", "color_weight_f"], ["cm_A"], equation="nchw,c->n"),
        helper.make_node("Einsum", ["input", "color_weight_f", "coords30_f"], ["cm_R"], equation="nchw,c,h->n"),
        helper.make_node("Einsum", ["input", "color_weight_f", "coords30_f"], ["cm_C"], equation="nchw,c,w->n"),
        helper.make_node("Einsum", ["input", "color_weight_f", "coords30_f", "coords30_f"], ["cm_RC"], equation="nchw,c,h,w->n"),
        helper.make_node("Sub", ["S_fs", "one_f"], ["cm_last"]),
        helper.make_node("Mul", ["cm_last", "cm_last"], ["cm_last_sq"]),
        helper.make_node("Div", ["cm_R", "cm_last"], ["cm_Rn"]),
        helper.make_node("Div", ["cm_C", "cm_last"], ["cm_Cn"]),
        helper.make_node("Div", ["cm_RC", "cm_last_sq"], ["cm_BR"]),
        helper.make_node("Sub", ["cm_Rn", "cm_BR"], ["cm_BL"]),
        helper.make_node("Sub", ["cm_Cn", "cm_BR"], ["cm_TR"]),
        helper.make_node("Sub", ["cm_A", "cm_Rn"], ["cm_TL0"]),
        helper.make_node("Sub", ["cm_TL0", "cm_Cn"], ["cm_TL1"]),
        helper.make_node("Add", ["cm_TL1", "cm_BR"], ["cm_TL"]),
        helper.make_node("Cast", ["cm_TL"], ["TL_ca"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["cm_TR"], ["TR_ca"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["cm_BL"], ["BL_ca"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["cm_BR"], ["BR_ca"], to=TensorProto.UINT8),
    ]
    del model.graph.node[:]
    model.graph.node.extend(old[:4] + moments + old[16:])
    model.graph.initializer.extend([
        numpy_helper.from_array(np.arange(30, dtype=np.float32), "coords30_f"),
        numpy_helper.from_array(np.array(1.0, dtype=np.float32), "one_f"),
    ])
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
