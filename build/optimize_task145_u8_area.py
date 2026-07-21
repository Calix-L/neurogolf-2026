#!/usr/bin/env python3
"""Replace task145 fp16 width/height area arithmetic with exact uint8 arithmetic."""
from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parent
src = ROOT / "tmp_v93/task145.onnx"
outdir = ROOT / "solvers_agent_task145_global"
outdir.mkdir(exist_ok=True)
dst = outdir / "task145_u8_area.onnx"

m = onnx.load(src)
nodes = []
for n in m.graph.node:
    if n.output and n.output[0] == "neg_width":
        nodes.append(helper.make_node("Sub", ["twenty_u8", "lr_sum_u8"], ["neg_width"], name="width_u8"))
    elif n.output and n.output[0] == "neg_height":
        nodes.append(helper.make_node("Sub", ["twenty_u8", "ud_sum_u8"], ["neg_height"], name="height_u8"))
    elif n.output and n.output[0] == "area":
        nodes.append(helper.make_node("Add", ["neg_width", "neg_height"], ["area"], name="area_sum_u8"))
    else:
        nodes.append(n)
del m.graph.node[:]
m.graph.node.extend(nodes)
for i in range(len(m.graph.initializer) - 1, -1, -1):
    if m.graph.initializer[i].name == "scale_f16":
        del m.graph.initializer[i]
del m.graph.value_info[:]
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, dst)
print(dst)
