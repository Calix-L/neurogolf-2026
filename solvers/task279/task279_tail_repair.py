#!/usr/bin/env python3
"""Repair the fused radius-2 task279 tail with one restricted flood."""

from pathlib import Path
import onnx
from onnx import helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "solvers_agent_task279_repair" / "task279_tail_r2_t3.onnx"
OUT = Path(__file__).with_name("task279_tail_repair.onnx")

model = onnx.load(SRC)
nodes = []
for node in model.graph.node:
    if node.output and node.output[0] == "cond_crop":
        nodes.extend([
            helper.make_node(
                "QLinearConv",
                ["flood_1", "scale_f", "zero_u8", "degree_k", "scale_f",
                 "zero_u8", "scale_f", "zero_u8"],
                ["repair_neighbor"], pads=[1, 1, 1, 1], name="repair_neighbor"),
            helper.make_node("Min", ["repair_neighbor", "blue"],
                             ["repair_flood"], name="repair_flood"),
        ])
        copied = onnx.NodeProto()
        copied.CopyFrom(node)
        copied.input[0] = "repair_flood"
        nodes.append(copied)
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
