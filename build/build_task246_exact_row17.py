"""Build the compact exact task246 solver, including legal endpoint row 17."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "external/neurogolf7300/submission7300+/task246.onnx"
OUTPUT = ROOT / "solvers_agent_task246_exact/task246.onnx"


model = onnx.load(SOURCE)
# Pad's optional axes input was added after opset 13.
for opset in model.opset_import:
    if opset.domain in ("", "ai.onnx"):
        opset.version = 18
initializers = {item.name: item for item in model.graph.initializer}
initializers["row_cmp"].CopyFrom(
    numpy_helper.from_array(
        np.arange(1, 18, dtype=np.uint8).reshape(17, 1), name="row_cmp"
    )
)

# Opset 18 Pad accepts compact begin/end pads for only the named axis.  Besides
# documenting the intended axes, this saves two parameters versus the original
# four-element full-rank pad vectors.
for name in ("row_pads", "col_pads"):
    model.graph.initializer.remove(initializers[name])
model.graph.initializer.extend(
    [
        numpy_helper.from_array(np.array([1, 12], np.int64), "row_pads"),
        numpy_helper.from_array(np.array([0], np.int64), "row_axis"),
        numpy_helper.from_array(np.array([1, 12], np.int64), "col_pads"),
        numpy_helper.from_array(np.array([1], np.int64), "col_axis"),
    ]
)

for node in model.graph.node:
    if node.op_type != "Pad":
        continue
    if node.output[0] == "row_code":
        node.input[:] = ["row_code_s", "row_pads", "", "row_axis"]
    elif node.output[0] == "col_code":
        node.input[:] = ["col_code_s", "col_pads", "row_max", "col_axis"]

affected = {
    "row_gt_min": [17, 1],
    "row_lt_max": [17, 1],
    "row_between": [17, 1],
    "is_row2": [17, 1],
    "row_tmp": [17, 1],
    "row_code_s": [17, 1],
}
for value_info in model.graph.value_info:
    shape = affected.get(value_info.name)
    if shape is None:
        continue
    dims = value_info.type.tensor_type.shape.dim
    del dims[:]
    for value in shape:
        dims.add().dim_value = value

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
