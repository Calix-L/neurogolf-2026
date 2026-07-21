#!/usr/bin/env python3
"""Store task022's very sparse P/S selectors as sparse initializers."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v207_pool" / "task022.onnx"
OUT = Path(__file__).resolve().parent / "task022_sparse_selectors.onnx"


def sparse_initializer(name: str, array: np.ndarray) -> onnx.SparseTensorProto:
    coordinates = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(coordinates.T)].astype(array.dtype, copy=False)
    return helper.make_sparse_tensor(
        numpy_helper.from_array(values, name=name),
        numpy_helper.from_array(coordinates, name=f"{name}_indices"),
        list(array.shape),
    )


def main() -> None:
    model = onnx.load(BASE)
    dense = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    for name in ("P", "S"):
        if name not in dense:
            raise RuntimeError(f"missing initializer {name}")

    kept = [init for init in model.graph.initializer if init.name not in {"P", "S"}]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.sparse_initializer.extend(
        [sparse_initializer("P", dense["P"]), sparse_initializer("S", dense["S"])]
    )
    # ONNX shape inference does not infer the type/rank of sparse initializers,
    # so declare them explicitly for the consuming Einsum.
    model.graph.value_info.extend(
        [
            helper.make_tensor_value_info("P", onnx.TensorProto.FLOAT, list(dense["P"].shape)),
            helper.make_tensor_value_info("S", onnx.TensorProto.FLOAT, list(dense["S"].shape)),
        ]
    )
    model.producer_name = "codex-task022-sparse-selectors"
    model = shape_inference.infer_shapes(model)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
