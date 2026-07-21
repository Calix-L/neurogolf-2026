#!/usr/bin/env python3
"""Render task008's compact union directly into the boolean graph output."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v159_task366_qmatmul" / "task008.onnx"
OUTPUT = Path(__file__).with_name("task008_equal_finalpad.onnx")


def build():
    model = onnx.load(SOURCE)
    wanted = {
        "union_lab", "union_r0", "union_c0", "union_padb", "union_padr",
        "lp_b", "lp_r",
    }
    nodes = []
    for node in reversed(model.graph.node):
        if any(out in wanted for out in node.output):
            nodes.append(node)
            wanted.update(x for x in node.input if x)
    nodes.reverse()
    nodes.extend([
        helper.make_node("Add", ["union_padb", "lp_b"], ["final_padb"]),
        helper.make_node("Add", ["union_padr", "lp_r"], ["final_padr"]),
        helper.make_node(
            "Concat", ["union_r0", "union_c0", "final_padb", "final_padr"],
            ["final_pads8"], axis=0,
        ),
        helper.make_node("Cast", ["final_pads8"], ["final_pads"], to=TensorProto.INT64),
        helper.make_node("Equal", ["union_lab", "chans"], ["small_onehot"]),
        helper.make_node(
            "Pad", ["small_onehot", "final_pads", "", "spatial_pad_axes"],
            ["output"], mode="constant",
        ),
    ])
    used = {x for node in nodes for x in node.input if x}
    initializers = [x for x in model.graph.initializer if x.name in used]
    graph = helper.make_graph(
        nodes,
        "task008_equal_finalpad",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.BOOL, [1, 10, 30, 30])],
        initializers,
    )
    result = helper.make_model(graph, opset_imports=list(model.opset_import), ir_version=model.ir_version)
    result = onnx.shape_inference.infer_shapes(result, strict_mode=True)
    placeholders = {
        "cyan_union": [1, 1, 1, 5],
        "redcrop": [1, 1, 1, 1],
        "redval": [1, 1, 1, 1],
        "red_union": [1, 1, 1, 5],
        "union_lab": [1, 1, 1, 5],
        "small_onehot": [1, 10, 1, 5],
    }
    for vi in result.graph.value_info:
        if vi.name not in placeholders:
            continue
        dims = vi.type.tensor_type.shape.dim
        del dims[:]
        for size in placeholders[vi.name]:
            dims.add().dim_value = size
    onnx.checker.check_model(result, full_check=True)
    return result


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
