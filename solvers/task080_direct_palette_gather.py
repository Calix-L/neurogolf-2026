#!/usr/bin/env python3
"""Read task080 center/edge/corner colors directly at the exemplar."""

from pathlib import Path

import onnx
from onnx import helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task080_dense_stride_bank.onnx"
OUTPUT = HERE / "task080_dense_stride_direct_palette.onnx"

model = onnx.load(SOURCE)
nodes = []
for node in model.graph.node:
    output = node.output[0] if node.output else ""
    if output == "safe_name_50":
        nodes.extend([
            helper.make_node("ReduceMax", ["safe_name_48"], ["center_rows"],
                             axes=[0, 1, 3], keepdims=0),
            helper.make_node("ReduceMax", ["safe_name_48"], ["center_cols"],
                             axes=[0, 1, 2], keepdims=0),
            helper.make_node("ArgMax", ["center_rows"], ["center_r"], axis=0, keepdims=1),
            helper.make_node("ArgMax", ["center_cols"], ["center_c"], axis=0, keepdims=1),
            helper.make_node("Sub", ["center_r", "safe_name_6"], ["north_r"]),
            helper.make_node("Add", ["center_c", "safe_name_6"], ["east_c"]),
            helper.make_node("Gather", ["safe_name_45", "center_r"], ["center_row"], axis=2),
            helper.make_node("Gather", ["center_row", "center_c"], ["safe_name_53"], axis=3),
            helper.make_node("Gather", ["safe_name_45", "north_r"], ["north_row"], axis=2),
            helper.make_node("Gather", ["north_row", "center_c"], ["safe_name_63"], axis=3),
            helper.make_node("Gather", ["north_row", "east_c"], ["safe_name_71"], axis=3),
        ])
    elif output in {"safe_name_49", "safe_name_53", "safe_name_60", "safe_name_63",
                    "safe_name_68", "safe_name_71"}:
        continue
    else:
        nodes.append(node)
del model.graph.node[:]
model.graph.node.extend(nodes)

used = {name for node in nodes for name in node.input}
kept = [x for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
