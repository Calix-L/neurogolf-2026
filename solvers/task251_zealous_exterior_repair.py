#!/usr/bin/env python3
"""Reject task251 false boxes using short exterior connectivity.

Zealous's four-ray test can combine sides from different boxes.  Non-red cells
where the ray test is false are certain exterior seeds.  Two 3x3 propagation
steps through non-red cells reach the observed false pockets, while genuine
box interiors remain isolated behind their red perimeter.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)
model = onnx.load(ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task251.onnx")
graph = model.graph

pad_index = next(i for i, node in enumerate(graph.node) if "fill30" in node.output)
repair = [
    helper.make_node("Sub", ["one_u8", "c2"], ["passable"], name="non_red"),
    helper.make_node("Cast", ["fill"], ["fill_u8"], to=TensorProto.UINT8,
                     name="fill_to_u8"),
    helper.make_node("Sub", ["passable", "fill_u8"], ["ext0"], name="exterior_seed"),
    helper.make_node("MaxPool", ["ext0"], ["extp1"], kernel_shape=[3, 3],
                     pads=[1, 1, 1, 1], strides=[1, 1], name="exterior_expand1"),
    helper.make_node("Min", ["extp1", "passable"], ["ext1"], name="exterior_clip1"),
    helper.make_node("MaxPool", ["ext1"], ["extp2"], kernel_shape=[3, 3],
                     pads=[1, 1, 1, 1], strides=[1, 1], name="exterior_expand2"),
    helper.make_node("Min", ["extp2", "passable"], ["ext2"], name="exterior_clip2"),
    helper.make_node("MaxPool", ["ext2"], ["extp3"], kernel_shape=[3, 3],
                     pads=[1, 1, 1, 1], strides=[1, 1], name="exterior_expand3"),
    helper.make_node("Min", ["extp3", "passable"], ["ext3"], name="exterior_clip3"),
    helper.make_node("Cast", ["ext3"], ["ext2_bool"], to=TensorProto.BOOL,
                     name="exterior_bool"),
    helper.make_node("Not", ["ext2_bool"], ["not_exterior"], name="interior_only"),
    helper.make_node("And", ["fill", "not_exterior"], ["fill_repaired"],
                     name="reject_false_boxes"),
]
for offset, node in enumerate(repair):
    graph.node.insert(pad_index + offset, node)
pad = next(node for node in graph.node if "fill30" in node.output)
pad.input[0] = "fill_repaired"

onnx.checker.check_model(model, full_check=True)
target = HERE / "task251_zealous_exterior_repair.onnx"
onnx.save(model, target)
print(target)
