#!/usr/bin/env python3
"""Replace task092's background canvas + horizontal ScatterND with row lookup."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v312_safe219_4189" / "task092.onnx"
OUT = Path(__file__).with_name("task092_rowtable.onnx")


model = onnx.load(SRC)
old = list(model.graph.node)
nodes = []

for node in old:
    output = node.output[0]
    if output in {"canvas", "hrow", "hrow64", "hindices", "hcanvas"}:
        continue
    copied = onnx.NodeProto()
    copied.CopyFrom(node)
    if output == "hupdates":
        # Every active row template must retain the out-of-grid sentinel in
        # columns beyond the real width, not ordinary background zero.
        assert copied.op_type == "Where"
        copied.input[2] = "col_canvas"
        nodes.append(copied)
        nodes.extend([
            helper.make_node("Reshape", ["row_ok", "flat30"], ["row_ok30"], name="row_ok30"),
            helper.make_node("Where", ["row_ok30", "lane5", "lane6"],
                             ["rowmap_base"], name="rowmap_base"),
            helper.make_node("Cast", ["r_low_u8"], ["hrow32_2d"],
                             name="hrow32_2d", to=TensorProto.INT32),
            helper.make_node("Reshape", ["hrow32_2d", "flat5"], ["hrow32"],
                             name="hrow32"),
            helper.make_node("ScatterElements", ["rowmap_base", "hrow32", "lane_ids"],
                             ["rowmap"], name="rowmap", axis=0),
            helper.make_node("Concat", ["hupdates", "col_canvas", "outside_row"],
                             ["htable"], name="htable", axis=2),
            helper.make_node("Gather", ["htable", "rowmap"], ["hcanvas"],
                             name="hcanvas", axis=2),
        ])
        continue
    nodes.append(copied)

del model.graph.node[:]
model.graph.node.extend(nodes)

drop = {"h_index_compact_pads", "h_index_axis"}
kept = [x for x in model.graph.initializer if x.name not in drop]
kept.extend([
    numpy_helper.from_array(np.array([30], np.int64), "flat30"),
    numpy_helper.from_array(np.array([5], np.int64), "flat5"),
    numpy_helper.from_array(np.array(5, np.int32), "lane5"),
    numpy_helper.from_array(np.array(6, np.int32), "lane6"),
    numpy_helper.from_array(np.arange(5, dtype=np.int32), "lane_ids"),
    numpy_helper.from_array(np.full((1, 1, 1, 30), 10, np.uint8), "outside_row"),
])
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
