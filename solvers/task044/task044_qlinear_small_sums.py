"""Use uint8 QLinearConv for task044's two bounded integer sums."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v178_pool" / "task044.onnx"
OUT = HERE / "task044_qlinear_small_sums.onnx"

m = onnx.load(SRC)
nodes = []
for node in m.graph.node:
    out0 = node.output[0] if node.output else ""
    if out0 == "hole_counts":
        nodes.append(helper.make_node(
            "QLinearConv",
            ["hole", "scale1", "zero_u8", "ones_5x10", "scale1", "zero_u8",
             "scale1", "zero_u8"],
            ["hole_counts"], name="hole_counts", kernel_shape=[5, 10],
            strides=[5, 1]))
        continue
    if out0 == "present_sum32":
        nodes.append(helper.make_node(
            "QLinearConv",
            ["present_u8", "scale1", "zero_u8", "out_colors", "scale1",
             "zero_u8", "scale1", "zero_u8"],
            ["present_sum"], name="present_sum", kernel_shape=[1, 1]))
        continue
    if out0 == "present_sum":
        continue
    nodes.append(node)
m.graph.ClearField("node")
m.graph.node.extend(nodes)

m.graph.initializer.append(
    numpy_helper.from_array(np.array(1, dtype=np.float32), "scale1"))

for vi in m.graph.value_info:
    if vi.name in {"hole_counts", "hole_top_n", "hole_bot_n"}:
        vi.type.tensor_type.elem_type = TensorProto.UINT8
kept_vi = [x for x in m.graph.value_info if x.name != "present_sum32"]
m.graph.ClearField("value_info")
m.graph.value_info.extend(kept_vi)
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
