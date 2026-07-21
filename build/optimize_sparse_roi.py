#!/usr/bin/env python3
"""Convert dense mostly-zero ROI initializers to legal sparse initializers."""
import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("src")
    p.add_argument("dst")
    p.add_argument("--name", default="rois")
    args = p.parse_args()
    model = onnx.load(args.src)
    dense = next(x for x in model.graph.initializer if x.name == args.name)
    array = numpy_helper.to_array(dense)
    coords = np.argwhere(array != 0).astype(np.int64)
    values = array[tuple(coords.T)]
    # Linear indices make the sparse initializer's dense rank unambiguous to
    # ONNX shape inference (the coordinate-matrix representation is inferred
    # as a sparse tensor value by some releases).
    flat_indices = np.ravel_multi_index(coords.T, array.shape).astype(np.int64)
    value_tensor = numpy_helper.from_array(values, args.name)
    index_tensor = numpy_helper.from_array(flat_indices, args.name + "_indices")
    sparse = helper.make_sparse_tensor(value_tensor, index_tensor, list(array.shape))
    model.graph.initializer.remove(dense)
    model.graph.sparse_initializer.append(sparse)
    onnx.checker.check_model(model, full_check=True)
    Path(args.dst).parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.dst)
    print(args.src, "->", args.dst, "nnz", len(values), "shape", array.shape)


if __name__ == "__main__":
    main()
