"""Repair the controlled task370 solver's missing fifth clipped stamp."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "datasets/zealous9230_neurogolf7300/submission7300+" / "task370.onnx"
OUTPUT = Path(__file__).resolve().parent / "task370_controlled_step5.onnx"


model = onnx.load(SOURCE)
initializers = {item.name: item for item in model.graph.initializer}

# The existing vectorized branch stamps offsets 3 and 4 from a clipped 3x3
# crop.  A length-3 sprite in a 20x20 canvas can still have pixels at offset 5
# (for example a final corner pixel), so extend the same already-bounds-checked
# branch by one lane.
initializers["kv34"].CopyFrom(
    numpy_helper.from_array(np.array([3, 4, 5], dtype=np.int8).reshape(3, 1, 1),
                            name="kv34")
)
initializers["shpf34"].CopyFrom(
    numpy_helper.from_array(np.array([48], dtype=np.int64), name="shpf34")
)

# A length-4 sprite can reach an edge on offset 3 while still retaining its
# far fourth row/column.  Reuse the existing 4x4 crop/offset vectors here.
nodes = list(model.graph.node)
nodes[93].input[1] = "roff4"
nodes[94].input[1] = "coff4"
nodes[100].input[1] = "crop4"

# Preserve the source model's explicit static shape annotations (the scorer
# needs them for its dynamic Slice), changing only tensors widened by this lane.
shapes = {
    "ksr34": [3, 1, 1], "ksc34": [3, 1, 1],
    "top34": [3, 1, 1], "left34": [3, 1, 1],
    "rows34": [3, 4, 1], "cols34": [3, 1, 4],
    "rc34": [3, 4, 1], "cc34": [3, 1, 4],
    "rok34": [3, 4, 1], "cok34": [3, 1, 4],
    "valid34": [3, 4, 4], "upd2d34": [1, 3, 4, 4],
    "upd34": [48], "rc16_34": [3, 4, 1], "cc16_34": [3, 1, 4],
    "rx20_34": [3, 4, 1], "flat2d34": [3, 4, 4], "flat34": [48],
    "flat16": [89], "flat_idx": [89], "flat_upd": [89],
}
for value_info in model.graph.value_info:
    if value_info.name not in shapes:
        continue
    dims = value_info.type.tensor_type.shape.dim
    del dims[:]
    for value in shapes[value_info.name]:
        dims.add().dim_value = value

used = {name for node in model.graph.node for name in node.input}
kept = [item for item in model.graph.initializer if item.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)

onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
