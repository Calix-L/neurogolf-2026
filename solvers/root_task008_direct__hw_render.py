#!/usr/bin/env python3
"""Render task008's two coloured components directly into the input HxW domain."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v162_task018_compact_core" / "task008.onnx"
OUTPUT = Path(__file__).with_name("task008_hw_render.onnx")


def build():
    model = onnx.load(SOURCE)
    wanted = {
        "redval", "cyan_patch", "tr", "tc", "tbot", "trt",
        "cyanrow", "cyancol", "cybot", "cyrt", "Hm1", "Wm1",
        "lab_pads",
    }
    nodes = []
    for node in reversed(model.graph.node):
        if any(output in wanted for output in node.output):
            nodes.append(node)
            wanted.update(value for value in node.input if value)
    nodes.reverse()
    nodes.extend([
        helper.make_node("Sub", ["Hm1", "tbot"], ["red_bottom"]),
        helper.make_node("Sub", ["Wm1", "trt"], ["red_right"]),
        helper.make_node(
            "Concat", ["tr", "tc", "red_bottom", "red_right"],
            ["red_hw_pads32"], axis=0,
        ),
        helper.make_node("Cast", ["red_hw_pads32"], ["red_hw_pads"],
                         to=TensorProto.INT64),
        helper.make_node(
            "Pad", ["redval", "red_hw_pads", "", "spatial_pad_axes"],
            ["red_hw"], mode="constant",
        ),
        helper.make_node("Sub", ["Hm1", "cybot"], ["cyan_bottom"]),
        helper.make_node("Sub", ["Wm1", "cyrt"], ["cyan_right"]),
        helper.make_node(
            "Concat", ["cyanrow", "cyancol", "cyan_bottom", "cyan_right"],
            ["cyan_hw_pads32"], axis=0,
        ),
        helper.make_node("Cast", ["cyan_hw_pads32"], ["cyan_hw_pads"],
                         to=TensorProto.INT64),
        helper.make_node(
            "Pad", ["cyan_patch", "cyan_hw_pads", "", "spatial_pad_axes"],
            ["cyan_hw"], mode="constant",
        ),
        helper.make_node("Max", ["red_hw", "cyan_hw"], ["lab_hw"]),
        helper.make_node(
            "Pad", ["lab_hw", "lab_pads", "u10", "spatial_pad_axes"],
            ["lab30"], mode="constant",
        ),
        helper.make_node("Equal", ["lab30", "chans"], ["output"]),
    ])
    used = {value for node in nodes for value in node.input if value}
    initializers = [item for item in model.graph.initializer if item.name in used]
    graph = helper.make_graph(
        nodes,
        "task008_hw_render",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializers,
    )
    result = helper.make_model(
        graph, opset_imports=list(model.opset_import), ir_version=model.ir_version
    )
    result = onnx.shape_inference.infer_shapes(result, strict_mode=True)
    # The official scorer profiles the first fixed example (14x9).  Dynamic
    # Slice/Pad shapes need concrete profile annotations just like the source
    # model; they do not constrain runtime dimensions.
    profile_shapes = {
        "redcrop": [1, 1, 2, 3],
        "redval": [1, 1, 2, 3],
        "red_hw": [1, 1, 14, 9],
        "cyan_hw": [1, 1, 14, 9],
        "lab_hw": [1, 1, 14, 9],
        "lab30": [1, 1, 30, 30],
    }
    for value_info in result.graph.value_info:
        shape = profile_shapes.get(value_info.name)
        if shape is None:
            continue
        dims = value_info.type.tensor_type.shape.dim
        del dims[:]
        for size in shape:
            dims.add().dim_value = size
    onnx.checker.check_model(result, full_check=True)
    return result


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
