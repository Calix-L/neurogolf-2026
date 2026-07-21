"""Remove task184's redundant all-ones summation tensor exactly."""
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
model = onnx.load(ROOT / "tmp_v215_pool" / "task184.onnx")
graph = model.graph

channel = next(value for value in graph.initializer if value.name == "channel_mask")
values = numpy_helper.to_array(channel)
assert values.shape == (1, 10)
channel.CopyFrom(numpy_helper.from_array(values.reshape(1, 1, 10), "channel_mask"))

changed = 0
for node in graph.node:
    if node.op_type != "Einsum" or "ones30" not in node.input:
        continue
    del node.input[list(node.input).index("ones30")]
    equation = next(a for a in node.attribute if a.name == "equation")
    if equation.s == b"nchw,ac,bw->nahb":
        equation.s = b"nchw,bac->nahb"
    elif equation.s == b"nchw,ac,bh->nabw":
        equation.s = b"nchw,bac->nabw"
    else:
        raise AssertionError(equation.s)
    changed += 1
assert changed == 2

# The live channel selector is also used by the final renderer.  Its added
# singleton dimension is an extent-one reduction axis there as well.
renderer = next(
    node
    for node in graph.node
    if node.op_type == "Einsum" and "row_onehot" in node.input
)
renderer_equation = next(a for a in renderer.attribute if a.name == "equation")
assert renderer_equation.s == b"nchw,ac,nahr,nakw->ncrk"
renderer_equation.s = b"nchw,zac,nahr,nakw->ncrk"

ones = next(value for value in graph.initializer if value.name == "ones30")
graph.initializer.remove(ones)
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_name("task184.onnx"))
