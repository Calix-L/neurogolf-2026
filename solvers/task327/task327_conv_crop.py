#!/usr/bin/env python3
"""Replace task327's dense 3x30 crop selectors with one cropped 1x1 Conv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v204_pool" / "task327.onnx"
OUTPUT = Path(__file__).resolve().parent / "task327_conv_crop.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    gb = next(i for i in graph.initializer if i.name == "gb")
    weights = onnx.numpy_helper.to_array(gb).reshape(1, 10, 1, 1).astype(np.float32)
    gb.CopyFrom(numpy_helper.from_array(weights, "gb"))
    assert graph.node[0].op_type == "Einsum" and list(graph.node[0].output) == ["cg"]
    graph.node[0].CopyFrom(helper.make_node(
        "Conv", ["input", "gb"], ["cg"], kernel_shape=[1, 1],
        pads=[0, 0, -27, -27], name="encode_top_left_3x3",
    ))
    used = {name for node in graph.node for name in node.input}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
