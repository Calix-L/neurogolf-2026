"""Quantize task094's exact 1/13-weight line scores to integer QLinearConv."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v177_pool" / "task094.onnx"
OUT = HERE / "task094_qlinear_integer_scores.onnx"

m = onnx.load(SRC)
nodes = []
for node in m.graph.node:
    out0 = node.output[0] if node.output else ""
    if out0 in {"row_score", "col_score"}:
        if out0 == "row_score":
            nodes.append(helper.make_node(
                "QLinearConv", ["blue_u8", "qscale", "qzero", "ones_h13",
                                "qscale", "qzero", "qscale", "qzero"],
                ["row_sum13"], name="row_sum13", kernel_shape=[1, 13]))
            nodes.append(helper.make_node(
                "QLinearConv", ["row_sum13", "qscale", "qzero", "line_v3",
                                "qscale", "qzero", "qscale", "qzero"],
                ["row_score"], name="row_score", kernel_shape=[3, 1],
                dilations=[2, 1]))
        else:
            nodes.append(helper.make_node(
                "QLinearConv", ["blue_u8", "qscale", "qzero", "ones_v13",
                                "qscale", "qzero", "qscale", "qzero"],
                ["col_sum13"], name="col_sum13", kernel_shape=[13, 1]))
            nodes.append(helper.make_node(
                "QLinearConv", ["col_sum13", "qscale", "qzero", "line_h3",
                                "qscale", "qzero", "qscale", "qzero"],
                ["col_score"], name="col_score", kernel_shape=[1, 3],
                dilations=[1, 2]))
        continue
    if out0 in {"row_b", "col_b"}:
        node.input[1] = "qthr20"
    if out0 == "row15":
        nodes.append(helper.make_node(
            "Pad", ["row9", "pads33", "", "axis2"], ["row15"],
            name="row15"))
        continue
    if out0 == "col15":
        nodes.append(helper.make_node(
            "Pad", ["col9", "pads33", "", "axis3"], ["col15"],
            name="col15"))
        continue
    nodes.append(node)
m.graph.ClearField("node")
m.graph.node.extend(nodes)

old = {x.name: numpy_helper.to_array(x) for x in m.graph.initializer}
kept = [x for x in m.graph.initializer
        if x.name not in {"Wrow", "Wcol", "thr", "zrow", "zcol"}]
kept.extend([
    numpy_helper.from_array(np.ones((1, 1, 1, 13), dtype=np.uint8), "ones_h13"),
    numpy_helper.from_array(np.ones((1, 1, 13, 1), dtype=np.uint8), "ones_v13"),
    numpy_helper.from_array(np.array([2, 1, 2], dtype=np.uint8).reshape(1, 1, 3, 1),
                            "line_v3"),
    numpy_helper.from_array(np.array([2, 1, 2], dtype=np.uint8).reshape(1, 1, 1, 3),
                            "line_h3"),
    numpy_helper.from_array(np.array(1, dtype=np.float32), "qscale"),
    numpy_helper.from_array(np.array(0, dtype=np.uint8), "qzero"),
    numpy_helper.from_array(np.array(20, dtype=np.uint8), "qthr20"),
    numpy_helper.from_array(np.array([3, 3], dtype=np.int64), "pads33"),
    numpy_helper.from_array(np.array([2], dtype=np.int64), "axis2"),
    numpy_helper.from_array(np.array([3], dtype=np.int64), "axis3"),
])
m.graph.ClearField("initializer")
m.graph.initializer.extend(kept)

for vi in m.graph.value_info:
    if vi.name in {"row_score", "col_score"}:
        vi.type.tensor_type.elem_type = TensorProto.UINT8
m.graph.value_info.extend([
    helper.make_tensor_value_info("row_sum13", TensorProto.UINT8, [1, 1, 13, 1]),
    helper.make_tensor_value_info("col_sum13", TensorProto.UINT8, [1, 1, 1, 13]),
])
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
