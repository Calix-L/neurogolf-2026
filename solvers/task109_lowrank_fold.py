#!/usr/bin/env python3
"""Factor task109's shared binary fold tensor inside its final Einsum."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v212_pool" / "task109.onnx"
OUT = Path(__file__).resolve().parent / "task109_lowrank_fold.onnx"


def main() -> None:
    model = onnx.load(BASE)
    fold = next(init for init in model.graph.initializer if init.name == "fold_T")
    tensor = np.asarray(numpy_helper.to_array(fold))
    assert tensor.shape == (4, 6, 30)
    assert tensor.dtype == np.float16
    assert set(np.unique(tensor)) == {np.float16(0), np.float16(1)}

    # The first 11 columns form a full-rank binary basis.  Every remaining
    # column is an exact {-1, 0, 1} integer combination of that basis.
    matrix = tensor.reshape(24, 30).astype(np.int64)
    basis = matrix[:, :11]
    assert np.linalg.matrix_rank(basis.astype(np.float64)) == 11
    coeff = np.rint(
        np.linalg.lstsq(
            basis.astype(np.float64), matrix.astype(np.float64), rcond=None
        )[0]
    ).astype(np.int64)
    assert np.array_equal(coeff[:, :11], np.eye(11, dtype=np.int64))
    assert set(np.unique(coeff)).issubset({-1, 0, 1})
    assert np.array_equal(basis @ coeff, matrix)

    fold_basis = numpy_helper.from_array(
        basis.reshape(4, 6, 11).astype(np.float16), name="fold_basis"
    )
    fold_coeff = numpy_helper.from_array(
        coeff.astype(np.float16), name="fold_coeff"
    )

    final = model.graph.node[-1]
    assert final.op_type == "Einsum"
    assert list(final.input) == [
        "SpatialFactor", "case_oh", "fold_T", "fold_T", "ColorFactor"
    ]
    equation = next(attr for attr in final.attribute if attr.name == "equation")
    assert equation.s == b"akhw,as,shi,swj,akc->acij"
    del final.input[:]
    final.input.extend(
        [
            "SpatialFactor",
            "case_oh",
            "fold_basis",
            "fold_coeff",
            "fold_basis",
            "fold_coeff",
            "ColorFactor",
        ]
    )
    # The r and q contractions are independent; both initializer tensors are
    # shared across the two occurrences and therefore counted only once.
    equation.s = b"akhw,as,shr,ri,swq,qj,akc->acij"

    kept = [init for init in model.graph.initializer if init.name != "fold_T"]
    assert len(kept) + 1 == len(model.graph.initializer)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept + [fold_basis, fold_coeff])

    # Keep the baseline's explicit Lwin shape.  Its Slice bounds are dynamic,
    # so ONNX shape inference cannot recover that fixed shape from scratch;
    # the official memory scorer requires it to score every intermediate.
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
