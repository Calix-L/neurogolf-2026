"""Compact task137 boolean color masks and vector reshapes."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper
from onnx import TensorProto

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v176_pool" / "task137.onnx"
OUT = HERE / "task137_where_color_masks.onnx"

m = onnx.load(SRC)
nodes = []
for node in m.graph.node:
    out0 = node.output[0] if node.output else ""
    if out0 in {"dr_ok_u8", "dc_ok_u8"}:
        continue
    if out0 == "color_idx":
        nodes.append(helper.make_node("Cast", ["color_idx0"], ["color_idx0_u8"],
                                      name="compact_color_index_u8",
                                      to=TensorProto.UINT8))
        nodes.append(helper.make_node("Add", ["color_idx0_u8", "one_u8"],
                                      ["color_u8"], name="color_u8"))
        continue
    if out0 == "color_u8":
        continue
    if out0 == "A_raw":
        nodes.append(helper.make_node(
            "Where", ["dr_mod_ok", "color_u8", "zero_u8"], ["A_raw"],
            name="compact_row_color"))
        continue
    if out0 == "B_raw":
        nodes.append(helper.make_node(
            "Where", ["dc_mod_ok", "color_u8", "zero_u8"], ["B_raw"],
            name="compact_col_color"))
        continue
    if node.op_type == "Reshape" and out0 in {"dr_col", "A_col"}:
        nodes.append(helper.make_node("Unsqueeze", [node.input[0], "axes_h1"],
                                      [out0], name=out0))
        continue
    if node.op_type == "Reshape" and out0 in {"dc_row", "B_row"}:
        nodes.append(helper.make_node("Unsqueeze", [node.input[0], "axes_1w"],
                                      [out0], name=out0))
        continue
    nodes.append(node)
m.graph.ClearField("node")
m.graph.node.extend(nodes)

kept = [x for x in m.graph.initializer
        if x.name not in {"shape_h1", "shape_1w", "one_i64"}]
kept.extend([
    numpy_helper.from_array(np.array([0, 1, 3], dtype=np.int64), "axes_h1"),
    numpy_helper.from_array(np.array([0, 1, 2], dtype=np.int64), "axes_1w"),
    numpy_helper.from_array(np.array(1, dtype=np.uint8), "one_u8"),
])
m.graph.ClearField("initializer")
m.graph.initializer.extend(kept)

m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
