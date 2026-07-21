#!/usr/bin/env python3
"""Low-cost multi-scale rectangle solver for task187."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = onnx.load(ROOT / "tmp_v321_safe367_fused" / "task187.onnx")
BRANCHES = [
    ("small", 5, [(h, w) for h in range(3, 6) for w in range(3, 6)]),
    ("main", 11, [(h, w) for h in range(8, 12) for w in range(8, 12)]),
    ("fixed46", 6, [(4, 6)]),
    ("fixed57", 7, [(5, 7), (6, 7)]),
    ("fixed107", 10, [(10, 7)]),
    ("fixed1112", 12, [(11, 12)]),
]


def init(array, name):
    return numpy_helper.from_array(np.asarray(array), name)


def build() -> onnx.ModelProto:
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])
    inits = [
        init(np.asarray([3, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.float32)
             .reshape(1, 10, 1, 1), "base_kernel"),
        init(np.uint8(3), "three_u8"), init(np.uint8(0), "zero_u8"),
        init(np.uint8(1), "one_u8"), init(np.float32(1), "q_scale"),
        init(np.uint8(0), "q_zero"),
        init(np.asarray([0, 0, 5, 5], dtype=np.int64), "pads"),
        init(np.asarray([2, 3], dtype=np.int64), "spatial_axes"),
        init(np.asarray([255, 1, 2, 3, 4, 5, 6, 7, 8, 9], dtype=np.uint8)
             .reshape(1, 10, 1, 1), "palette"),
    ]
    nodes = [
        helper.make_node("Conv", ["input", "base_kernel"], ["base_f"],
                         kernel_shape=[1, 1], pads=[0, 0, -5, -5]),
        helper.make_node("Cast", ["base_f"], ["base_u"], to=TensorProto.UINT8),
        helper.make_node("Equal", ["base_u", "three_u8"], ["background_b"]),
        helper.make_node("Cast", ["background_b"], ["background_u"],
                         to=TensorProto.UINT8),
        helper.make_node("Equal", ["base_u", "zero_u8"], ["outside_b"]),
        helper.make_node("Not", ["outside_b"], ["valid_b"]),
        helper.make_node("Xor", ["valid_b", "background_b"], ["wall_b"]),
        helper.make_node("Cast", ["wall_b"], ["wall_u"], to=TensorProto.UINT8),
    ]
    branch_outputs = []
    for tag, kernel, sizes in BRANCHES:
        border = np.zeros((len(sizes), 1, kernel, kernel), dtype=np.uint8)
        fill = np.zeros((1, len(sizes), kernel, kernel), dtype=np.uint8)
        perimeter = np.empty((1, len(sizes), 1, 1), dtype=np.uint8)
        for channel, (height, width) in enumerate(sizes):
            border[channel, 0, 0, :width] = 1
            border[channel, 0, height - 1, :width] = 1
            border[channel, 0, :height, 0] = 1
            border[channel, 0, :height, width - 1] = 1
            perimeter[0, channel, 0, 0] = 2 * height + 2 * width - 4
            for dy in range(1, height - 1):
                for dx in range(1, width - 1):
                    fill[0, channel, kernel - 1 - dy, kernel - 1 - dx] = 1
        inits.extend([init(border, f"{tag}_border"),
                      init(fill, f"{tag}_fill"),
                      init(perimeter, f"{tag}_perimeter")])
        nodes.extend([
            helper.make_node(
                "QLinearConv",
                ["wall_u", "q_scale", "q_zero", f"{tag}_border", "q_scale",
                 "q_zero", "q_scale", "q_zero"], [f"{tag}_counts"],
                kernel_shape=[kernel, kernel]),
            helper.make_node("Equal", [f"{tag}_counts", f"{tag}_perimeter"],
                             [f"{tag}_anchors_b"]),
            helper.make_node("Cast", [f"{tag}_anchors_b"], [f"{tag}_anchors_u"],
                             to=TensorProto.UINT8),
            helper.make_node(
                "QLinearConv",
                [f"{tag}_anchors_u", "q_scale", "q_zero", f"{tag}_fill",
                 "q_scale", "q_zero", "q_scale", "q_zero"], [f"{tag}_fills"],
                kernel_shape=[kernel, kernel],
                pads=[kernel - 1, kernel - 1, kernel - 1, kernel - 1]),
            helper.make_node("Min", [f"{tag}_fills", "one_u8"],
                             [f"{tag}_any"]),
        ])
        branch_outputs.append(f"{tag}_any")
    nodes.extend([
        helper.make_node("Max", branch_outputs, ["fill_any"]),
        helper.make_node("BitwiseAnd", ["fill_any", "background_u"], ["red_u"]),
        helper.make_node("Sub", ["base_u", "red_u"], ["labels25"]),
        helper.make_node("Pad", ["labels25", "pads", "", "spatial_axes"],
                         ["labels30"]),
        helper.make_node("Equal", ["labels30", "palette"], ["output"]),
    ])
    graph = helper.make_graph(nodes, "task187_multiscale_rectangles", [x], [y], inits)
    model = helper.make_model(graph, ir_version=SOURCE.ir_version,
                              opset_imports=list(SOURCE.opset_import))
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    target = HERE / "task187_rectangle_multiscale.onnx"
    onnx.save(build(), target)
    print(target)
