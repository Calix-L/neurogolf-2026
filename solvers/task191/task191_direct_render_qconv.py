#!/usr/bin/env python3
"""Task191: fuse class decoding and 23->30 padding into the graph output."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v164_task017_broadcast" / "task191.onnx"
OUTPUT = Path(__file__).with_name("task191_direct_render_qconv.onnx")


def build():
    model = onnx.load(SOURCE)
    graph = model.graph
    nodes = []
    for node in graph.node:
        if node.output and node.output[0] in {"yellow4_i8", "color", "color_30", "output"}:
            continue
        nodes.append(node)

    # paint_u8_q is 0 or saturated 255.  yellow is 0/1.  A final quantized
    # affine map produces positive logits exactly for background, blue, and
    # yellow.  Asymmetric Conv padding grows the 23x23 field to the required
    # 30x30 output; padded positions are zero in every channel.
    nodes.extend([
        helper.make_node(
            "Concat", ["yellow", "paint_u8_q"], ["render_features"], axis=1,
            name="render_features",
        ),
        helper.make_node(
            "QLinearConv",
            ["render_features", "task191_q_scale", "task191_zero_u8",
             "render_weights", "task191_q_scale", "task191_zero_i8",
             "task191_q_scale", "task191_zero_u8", "render_bias"],
            ["output"], kernel_shape=[1, 1], pads=[0, 0, 7, 7],
            name="direct_render_qconv",
        ),
    ])

    weights = np.zeros((10, 2, 1, 1), dtype=np.int8)
    bias = np.zeros(10, dtype=np.int32)
    # background = clamp(1 - yellow - paint, 0, 255)
    weights[0, :, 0, 0] = -1
    bias[0] = 1
    # blue = paint; yellow = yellow
    weights[1, 1, 0, 0] = 1
    weights[4, 0, 0, 0] = 1

    used = {name for node in nodes for name in node.input if name}
    kept = [item for item in graph.initializer if item.name in used]
    kept.extend([
        numpy_helper.from_array(weights, "render_weights"),
        numpy_helper.from_array(bias, "render_bias"),
    ])
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.initializer[:]
    graph.initializer.extend(kept)
    del graph.value_info[:]
    del graph.output[:]
    graph.output.extend([
        helper.make_tensor_value_info("output", TensorProto.UINT8, [1, 10, 30, 30])
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
