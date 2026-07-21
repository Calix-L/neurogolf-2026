#!/usr/bin/env python3
"""Probe sparse QLinearConv weights in the current exact task349 graph."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v320_safe191_render" / "task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_sparse_weights.onnx"


def sparse_tensor(tensor: onnx.TensorProto) -> onnx.SparseTensorProto:
    array = numpy_helper.to_array(tensor)
    coords = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(coords.T)]
    return helper.make_sparse_tensor(
        numpy_helper.from_array(values, tensor.name),
        numpy_helper.from_array(coords, tensor.name + "_indices"),
        list(array.shape),
    )


def main() -> None:
    model = onnx.load(SOURCE)
    names = {"direct_ring_halo_w", "direct_protected_w__cropped_6", "k_u8"}
    dense = [x for x in model.graph.initializer if x.name in names]
    for tensor in dense:
        model.graph.initializer.remove(tensor)
        model.graph.sparse_initializer.append(sparse_tensor(tensor))
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
