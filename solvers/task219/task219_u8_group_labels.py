#!/usr/bin/env python3
"""Keep task219's cumulative group labels in UINT8."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task219_i8idx_fused_masks.onnx"
OUTPUT = HERE / "task219_u8labels_i8idx_fused_masks.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    cast = next(n for n in model.graph.node if n.output and n.output[0] == "cas_26")
    next(a for a in cast.attribute if a.name == "to").i = TensorProto.UINT8
    names = {"k_122", "k_126", "k_308", "k_384", "k_460"}
    for index, item in enumerate(model.graph.initializer):
        if item.name not in names:
            continue
        value = np.asarray(onnx.numpy_helper.to_array(item), dtype=np.uint8)
        model.graph.initializer[index].CopyFrom(numpy_helper.from_array(value, item.name))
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
