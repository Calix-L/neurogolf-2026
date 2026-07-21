#!/usr/bin/env python3
"""Replace task106's dense top-left 3x3 selector with a cropped 1x1 Conv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v203_pool" / "task106.onnx"
OUTPUT = Path(__file__).resolve().parent / "task106_conv_crop.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    color = next(i for i in graph.initializer if i.name == "c_1")
    weights = onnx.numpy_helper.to_array(color).reshape(1, 10, 1, 1).astype(np.float32)
    color.CopyFrom(numpy_helper.from_array(weights, "c_1"))
    graph.initializer.extend([
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), "crop_channel_axis")
    ])

    assert graph.node[0].op_type == "Einsum" and list(graph.node[0].output) == ["einsum_3"]
    replacement = [
        helper.make_node(
            "Conv", ["input", "c_1"], ["encoded_crop4"], kernel_shape=[1, 1],
            pads=[0, 0, -27, -27], name="encode_top_left_3x3",
        ),
        helper.make_node(
            "Squeeze", ["encoded_crop4", "crop_channel_axis"], ["einsum_3"],
            name="drop_singleton_channel",
        ),
    ]
    rebuilt = replacement + list(graph.node[1:])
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
