"""Compact task397 update duplication and singleton views."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v178_pool" / "task397.onnx"
OUT = HERE / "task397_compact_updates.onnx"

m = onnx.load(SRC)
nodes = []
for node in m.graph.node:
    out0 = node.output[0] if node.output else ""
    if out0 == "idx_d":
        node.input[:] = ["idx_c", "one_i32"]
    if node.op_type == "Reshape" and out0 in {"u1", "u2", "u3", "u4"}:
        nodes.append(helper.make_node(
            "Split", [node.input[0]], [f"{out0}_0", f"{out0}_1", f"{out0}_2"],
            name=out0 + "_split", axis=0, num_outputs=3))
        continue
    if node.op_type == "Reshape" and out0 == "base31":
        nodes.append(helper.make_node("Split", [node.input[0]],
                                      ["base_0", "base_1", "base_2"],
                                      name="compact_base_split", axis=0, num_outputs=3))
        continue
    if out0 == "u34":
        ordered = []
        for i in range(3):
            for stem in ("u1", "u2", "u3", "u4"):
                ordered.extend([f"{stem}_{i}", f"{stem}_{i}"])
        nodes.append(helper.make_node(
            "Concat", ordered, ["updates"], name="compact_repeat_updates", axis=0))
        continue
    if out0 == "u341":
        continue
    if out0 == "updates342":
        continue
    if out0 == "updates":
        continue
    if out0 == "scatter_idx38":
        for i in range(3):
            nodes.append(helper.make_node("Add", [f"base_{i}", "flat_offsets"],
                                          [f"scatter_{i}"],
                                          name=f"compact_scatter_{i}"))
        continue
    if out0 == "scatter_idx":
        nodes.append(helper.make_node("Concat", ["scatter_0", "scatter_1", "scatter_2"],
                                      ["scatter_idx"], name="scatter_idx", axis=0))
        continue
    nodes.append(node)
m.graph.ClearField("node")
m.graph.node.extend(nodes)

kept = [x for x in m.graph.initializer
        if x.name not in {"eleven_i32", "shape31", "axes2", "shape342", "shape24",
                          "flat_offsets"}]
kept.append(numpy_helper.from_array(
    np.array([10, 11, 20, 21, 30, 31, 40, 41], dtype=np.int32), "flat_offsets"))
m.graph.ClearField("initializer")
m.graph.initializer.extend(kept)

kept_vi = [x for x in m.graph.value_info
           if x.name not in {"u1", "u2", "u3", "u4", "u34", "u341", "updates342",
                             "base31", "scatter_idx38"}]
m.graph.ClearField("value_info")
m.graph.value_info.extend(kept_vi)
for stem in ("u1", "u2", "u3", "u4"):
    for i in range(3):
        m.graph.value_info.append(
            helper.make_tensor_value_info(f"{stem}_{i}", onnx.TensorProto.BOOL, [1]))
for i in range(3):
    m.graph.value_info.append(
        helper.make_tensor_value_info(f"base_{i}", onnx.TensorProto.INT32, [1]))
    m.graph.value_info.append(
        helper.make_tensor_value_info(f"scatter_{i}", onnx.TensorProto.INT32, [8]))
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
