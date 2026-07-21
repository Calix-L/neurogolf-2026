#!/usr/bin/env python3
"""Replace task133's three static kernel Pads by shared identity QLinearConv."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path(__file__).resolve().parent / "task133_u8_selected_directions.onnx"
OUTPUT = Path(__file__).resolve().parent / "task133_qpad_static_kernels.onnx"


PAD_BY_OUTPUT = {
    "pat12": ("pat_flip", [0, 0, 9, 9]),
    "k2_12": ("k2", [0, 0, 6, 6]),
    "k3_12": ("k3", [0, 0, 3, 3]),
}


def build() -> Path:
    model = onnx.load(SOURCE)
    nodes = []
    for raw in model.graph.node:
        output = raw.output[0] if raw.output else ""
        if output in PAD_BY_OUTPUT:
            source, pads = PAD_BY_OUTPUT[output]
            nodes.append(helper.make_node(
                "QLinearConv",
                [source, "__reducesum_qconv_scale_one", "qzp",
                 "one_i8", "__reducesum_qconv_scale_one", "c0_i8",
                 "__reducesum_qconv_scale_one", "qzp"],
                [output],
                pads=pads,
            ))
        elif output == "Hs_i":
            nodes.extend([
                helper.make_node(
                    "Sub", ["Hs_clip_i8_4d", "one_i8"], ["scale_idx_i8_4d"]
                ),
                helper.make_node(
                    "Reshape", ["scale_idx_i8_4d", "topk4"], ["scale_idx"]
                ),
            ])
        elif output == "scale_idx":
            continue
        else:
            nodes.append(deepcopy(raw))
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    kept = [
        deepcopy(item) for item in model.graph.initializer
        if item.name not in {"compact_pads_0", "compact_pads_1", "compact_pads_2"}
    ]
    one_i8 = next(item for item in kept if item.name == "one_i8")
    one_i8.CopyFrom(numpy_helper.from_array(
        np.ones((1, 1, 1, 1), dtype=np.int8), "one_i8"
    ))
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    stale = {"Hs_i", "scale_idx", "dym1", "dxm1"}
    kept_values = [
        deepcopy(value) for value in model.graph.value_info if value.name not in stale
    ]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_values)
    model.graph.value_info.extend([
        helper.make_tensor_value_info("scale_idx_i8_4d", TensorProto.INT8, [1, 4, 1, 1]),
        helper.make_tensor_value_info("scale_idx", TensorProto.INT8, [4]),
        helper.make_tensor_value_info("dym1", TensorProto.INT8, [1, 1, 1, 1]),
        helper.make_tensor_value_info("dxm1", TensorProto.INT8, [1, 1, 1, 1]),
    ])

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__": print(build())
