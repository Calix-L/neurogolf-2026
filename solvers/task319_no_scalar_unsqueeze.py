"""Remove two scalar Unsqueeze nodes whose following vector BitShift broadcasts directly."""
from pathlib import Path
import onnx

HERE = Path(__file__).resolve().parent
m = onnx.load(HERE / "task319_argmax_bit_bounds.onnx")

rewrites = {"safe_name_103": "safe_name_102", "safe_name_139": "safe_name_138"}
kept = []
for node in m.graph.node:
    if node.op_type == "Unsqueeze" and node.output and node.output[0] in rewrites:
        continue
    for i, name in enumerate(node.input):
        if name in rewrites:
            node.input[i] = rewrites[name]
    kept.append(node)
m.graph.ClearField("node")
m.graph.node.extend(kept)
m.graph.ClearField("value_info")
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
out = HERE / "task319_argmax_no_scalar_unsqueeze.onnx"
onnx.save(m, out)
print(out)
