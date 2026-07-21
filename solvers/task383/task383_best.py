#!/usr/bin/env python3
"""Final exact task383 candidate: bool box presence before fp16 contraction."""

from pathlib import Path
import onnx
from onnx import TensorProto, helper

HERE = Path(__file__).resolve().parent
model = onnx.load(HERE / "task383_rank2_fp16.onnx")
g = model.graph
by_output = {out: node for node in g.node for out in node.output}

# box_c is a non-negative integer count.  Its old Min(count, 1) materialised a
# 40-byte float tensor used only by the final fp16 cast.  Boolean presence is
# strictly identical here and costs 10 bytes.
presence = by_output["boxp"]
presence.op_type = "Cast"
presence.input[:] = ["box_c"]
del presence.attribute[:]
presence.attribute.extend([helper.make_attribute("to", TensorProto.BOOL)])
presence.output[0] = "boxp_bool"
by_output["boxp_f16"].input[0] = "boxp_bool"

del g.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
out = HERE / "task383_rank2_fp16_boolbox.onnx"
onnx.save(model, out)
print(out)
