#!/usr/bin/env python3
"""Store task198's sparse room-routing tensor as a sparse initializer."""

from pathlib import Path
import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUTDIR = Path(__file__).resolve().parent
OUTDIR.mkdir(exist_ok=True)
OUT = OUTDIR / "task198_sparse_rm.onnx"
model = onnx.load(ROOT / "tmp_v93" / "task198.onnx")
item = next(x for x in model.graph.initializer if x.name == "rm32")
array = numpy_helper.to_array(item)
coords = np.argwhere(array != 0).astype(np.int64)
values = array[tuple(coords.T)].astype(np.float32)
sparse = onnx.helper.make_sparse_tensor(
    numpy_helper.from_array(values, "rm32"),
    numpy_helper.from_array(coords, "rm32_indices"),
    list(array.shape),
)
kept = [x for x in model.graph.initializer if x.name != "rm32"]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.sparse_initializer.append(sparse)
del model.graph.value_info[:]
model.graph.value_info.append(
    onnx.helper.make_sparse_tensor_value_info("rm32", onnx.TensorProto.FLOAT, [3, 7, 30])
)
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT)
print(OUT)
