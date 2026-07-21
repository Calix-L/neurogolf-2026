#!/usr/bin/env python3
"""Build a rank-8 exact-support spatial factor for task095."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
HERE.mkdir(exist_ok=True)

# The 9x9 symmetric tridiagonal matrix with diagonal one and this off-diagonal
# has one zero eigenvalue and eight positive eigenvalues.  It therefore keeps
# exact one-cell spatial support while requiring only eight factors.
offdiag = 1.0 / (2.0 * np.cos(np.pi / 10.0))
kernel = np.eye(9, dtype=np.float64)
kernel[np.arange(8), np.arange(1, 9)] = offdiag
kernel[np.arange(1, 9), np.arange(8)] = offdiag
# Use the sparse singular Cholesky factor instead of a dense eigenfactor.  Rows
# more than one position apart then have disjoint supports, so their dot
# products are exactly zero even in float32 (no cancellation leakage).
values = np.linalg.eigvalsh(kernel)
assert int((values > 1e-10).sum()) == 8
factor9 = np.zeros((9, 8), dtype=np.float64)
factor9[0, 0] = 1.0
for row in range(1, 8):
    factor9[row, row - 1] = offdiag / factor9[row - 1, row - 1]
    factor9[row, row] = np.sqrt(1.0 - factor9[row, row - 1] ** 2)
factor9[8, 7] = offdiag / factor9[7, 7]
assert abs(factor9[8, 7] ** 2 - 1.0) < 1e-12
factor = np.zeros((30, 8), dtype=np.float32)
factor[:9] = factor9.astype(np.float32)

model = onnx.load(ROOT / "tmp_v107" / "task095.onnx")
old = next(item for item in model.graph.initializer if item.name == "V")
old.CopyFrom(numpy_helper.from_array(factor, "V"))
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
target = HERE / "task095_rank8_singular.onnx"
onnx.save(model, target)
print(target)
print("eigenvalues", values.tolist())
print("max_reconstruction_error", float(np.abs(factor9 @ factor9.T - kernel).max()))
