#!/usr/bin/env python3
"""Repair compact task018 component bounding projections in 1-D."""
from pathlib import Path
import sys
import os
import onnx
import numpy as np
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))
from opt_common import topological_sort

SRC = ROOT / "solvers_agent_task018_analytic" / "task018_compact_coord_i8.onnx"
tag = os.environ.get("PROJ", "123_467")
OUT = Path(__file__).resolve().parent / f"task018_projection_repair_{tag}.onnx"
m = onnx.load(SRC)

targets = {
    "ana_safe_name_123": ("safe_name_116", 2),
    "ana_safe_name_467": ("safe_name_430", 3),
}
catalog = {
    "123": ("safe_name_116", 2), "148": ("safe_name_116", 3),
    "438": ("safe_name_430", 2), "467": ("safe_name_430", 3),
}
targets = {"ana_safe_name_" + key: catalog[key] for key in tag.split("_")}
nodes = []
for node in m.graph.node:
    out = node.output[0] if node.output else ""
    if out not in targets:
        nodes.append(node)
        continue
    occupancy, axis = targets[out]
    compact = out + "_compact"
    grown = out + "_grown"
    allowed = out + "_allowed"
    repaired = out + "_repaired"
    compact_f16 = out + "_compact_f16"
    compact_count = out + "_compact_count"
    needs_repair = out + "_needs_repair"
    node.output[0] = compact
    nodes.extend([
        node,
        helper.make_node("MaxPool", [compact], [grown], kernel_shape=[3],
                         pads=[1, 1], strides=[1], name=grown),
        helper.make_node("ReduceMax", [occupancy], [allowed], axes=[axis - 2],
                         keepdims=0, name=allowed),
        helper.make_node("Min", [grown, allowed], [repaired], name=out + "_repair"),
        helper.make_node("Cast", [compact], [compact_f16], to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", [compact_f16], [compact_count], keepdims=0),
        helper.make_node("Equal", [compact_count, "repair_count3_f16"], [needs_repair]),
        helper.make_node("Where", [needs_repair, repaired, compact], [out]),
    ])

del m.graph.node[:]
m.graph.node.extend(nodes)
m.graph.initializer.append(numpy_helper.from_array(np.asarray(3, np.float16),
                                                    "repair_count3_f16"))
m = topological_sort(m)
m = onnx.shape_inference.infer_shapes(m, strict_mode=False)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
