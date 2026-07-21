"""Extend task246 controlled solver to the generator's legal row 17."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task246.onnx"
OUTPUT = Path(__file__).resolve().parent / "task246_controlled_row17.onnx"


model = onnx.load(SOURCE)
initializers = {item.name: item for item in model.graph.initializer}
initializers["row_cmp"].CopyFrom(
    numpy_helper.from_array(np.arange(1, 18, dtype=np.uint8).reshape(17, 1),
                            name="row_cmp")
)
initializers["row_pads"].CopyFrom(
    numpy_helper.from_array(np.array([1, 0, 12, 0], dtype=np.int64),
                            name="row_pads")
)

affected = {
    "row_gt_min": [17, 1], "row_lt_max": [17, 1],
    "row_between": [17, 1], "is_row2": [17, 1],
    "row_tmp": [17, 1], "row_code_s": [17, 1],
}
for value_info in model.graph.value_info:
    if value_info.name not in affected:
        continue
    dims = value_info.type.tensor_type.shape.dim
    del dims[:]
    for value in affected[value_info.name]:
        dims.add().dim_value = value

onnx.checker.check_model(model, full_check=True)
OUTPUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
