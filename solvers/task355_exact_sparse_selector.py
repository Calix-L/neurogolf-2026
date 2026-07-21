#!/usr/bin/env python3
"""Compress task355's exact scorer with a safe sparse-color selector."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)

model = onnx.load(ROOT / "tmp_v107/task355.onnx")

# Generator grids have area >=100.  The perturbation color occurs at most
# 0+1+2+3+4+5 minus the two unused distinct counts, hence <=14 times, while a
# quadrant base color occurs at least 5*5-5=20 times.  GAP divides by the fixed
# padded area 900, so 19.5/900 strictly separates the two groups.  Absent colors
# are selected too, but contribute exactly zero wherever multiplied by input.
selector = [
    helper.make_node("GlobalAveragePool", ["input"], ["counts"]),
    helper.make_node("Less", ["counts", "sparse_limit"], ["sparse_b"]),
    helper.make_node("Cast", ["sparse_b"], ["selAf"], to=TensorProto.FLOAT),
]

remaining = list(model.graph.node[6:])
sa, sb = remaining[0], remaining[1]
next(a for a in sa.attribute if a.name == "equation").s = b"nahw,naij,nchv,ncuw->ncij"
next(a for a in sb.attribute if a.name == "equation").s = (
    b"nahw,naij,nchv,nchp,ncuw,ncqw->ncij")
# Keeping the singleton spatial axes through the score path avoids a separate
# Squeeze tensor.  Adapt the final direct output projection accordingly.
final = remaining[-1]
next(a for a in final.attribute if a.name == "equation").s = b"ncij,h,w->nchw"
del model.graph.node[:]
model.graph.node.extend(selector + remaining)

remove = {"iota10i", "zero", "big"}
kept = [item for item in model.graph.initializer if item.name not in remove]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.initializer.append(numpy_helper.from_array(
    np.array(19.5 / 900.0, dtype=np.float32), "sparse_limit"))

del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
target = HERE / "task355_exact_sparse_selector.onnx"
onnx.save(model, target)
print(target)
