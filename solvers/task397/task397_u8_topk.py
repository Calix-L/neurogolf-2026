"""Remove task397's FP16 TopK staging when ORT supports native uint8 TopK."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v178_pool" / "task397.onnx"
OUT = HERE / "task397_u8_topk.onnx"

m = onnx.load(SRC)
nodes = []
for node in m.graph.node:
    out0 = node.output[0] if node.output else ""
    if out0 == "min4_f":
        continue
    if node.op_type == "TopK" and out0 == "top_vals":
        node.input[0] = "min4_flat"
    if out0 == "valid":
        node.input[1] = "zero_u8"
    nodes.append(node)
m.graph.ClearField("node")
m.graph.node.extend(nodes)

kept = [x for x in m.graph.initializer if x.name != "zero_f"]
kept.extend([
    numpy_helper.from_array(np.array(0, dtype=np.uint8), "zero_u8"),
])
m.graph.ClearField("initializer")
m.graph.initializer.extend(kept)

for vi in m.graph.value_info:
    if vi.name == "top_vals":
        vi.type.tensor_type.elem_type = TensorProto.UINT8
kept_vi = [x for x in m.graph.value_info if x.name != "min4_f"]
m.graph.ClearField("value_info")
m.graph.value_info.extend(kept_vi)
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
