#!/usr/bin/env python3
"""Replace task214's dense 30x3 coordinate selector with a cropped 1x1 Conv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v201_pool" / "task214.onnx"
OUTPUT = Path(__file__).resolve().parent / "task214_conv_crop.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    cw = next(i for i in graph.initializer if i.name == "cw")
    weights = onnx.numpy_helper.to_array(cw).reshape(1, 10, 1, 1).astype(np.float32)
    cw.CopyFrom(numpy_helper.from_array(weights, "cw"))

    first = graph.node[0]
    assert first.op_type == "Einsum" and list(first.output) == ["cg"]
    replacement = helper.make_node(
        "Conv", ["input", "cw"], ["cg"], kernel_shape=[1, 1],
        pads=[0, 0, -27, -27], name="encode_top_left_3x3",
    )
    rebuilt = [replacement, *graph.node[1:]]
    del graph.node[:]
    graph.node.extend(rebuilt)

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
