"""Compact foreground filtering and scalar index broadcasting in task069."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v176_pool" / "task069.onnx"
OUT = HERE / "task069_compact_foreground.onnx"

m = onnx.load(SRC)
m.opset_import[0].version = 18
nodes = []
inserted = False
for node in m.graph.node:
    out0 = node.output[0] if node.output else ""
    # Replace g0, n8, And(F) and the later Kcol Where by:
    #   Kcol = 0 if color==8 else idx; F = Kcol>0.
    if out0 in {"g0", "n8", "F_bool", "Kcol"}:
        continue
    if out0 == "C_u8" and not inserted:
        nodes.append(node)
        nodes.append(helper.make_node(
            "Where", ["C_bool", "c0u8", "idx"], ["Kcol"],
            name="compact_drop_color8"))
        nodes.append(helper.make_node(
            "Greater", ["Kcol", "c0u8"], ["F_bool"],
            name="compact_foreground"))
        inserted = True
        continue
    if out0 in {"ktop1", "kleft1"}:
        continue
    if out0 == "rowsel":
        node.input[0] = "ktop"
    if out0 == "colsel":
        node.input[0] = "kleft"
    if node.op_type == "ReduceMax" and out0 in {"rowhas", "colhas", "nF"}:
        axes_name = {"rowhas": "axes013", "colhas": "r012", "nF": "r0123"}[out0]
        node.input.append(axes_name)
        kept_attrs = [a for a in node.attribute if a.name != "axes"]
        node.ClearField("attribute")
        node.attribute.extend(kept_attrs)
    if node.op_type == "Pad" and out0 in {"Kpad", "plane_pad"}:
        node.input.append("axes23")
    nodes.append(node)

m.graph.ClearField("node")
m.graph.node.extend(nodes)

new_init = []
for init in m.graph.initializer:
    if init.name == "pad_patch":
        new_init.append(numpy_helper.from_array(
            np.array([0, 0, 2, 3], dtype=np.int64), "pad_patch"))
    elif init.name == "pad_out":
        new_init.append(numpy_helper.from_array(
            np.array([0, 0, 20, 20], dtype=np.int64), "pad_out"))
    else:
        new_init.append(init)
new_init.extend([
    numpy_helper.from_array(np.array([0, 1, 3], dtype=np.int64), "axes013"),
    numpy_helper.from_array(np.array([2, 3], dtype=np.int64), "axes23"),
])
m.graph.ClearField("initializer")
m.graph.initializer.extend(new_init)

# Retain source value_info but drop removed tensors and scalar Unsqueeze views.
kept_vi = [x for x in m.graph.value_info
           if x.name not in {"g0", "n8", "ktop1", "kleft1"}]
m.graph.ClearField("value_info")
m.graph.value_info.extend(kept_vi)
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
