#!/usr/bin/env python3
"""Exact task233 compaction using sparse constants and spatial-only axes.

The official scorer charges sparse initializers by stored values.  v165 has
large all-zero ScatterElements bases and several sparse selectors stored as
dense tensors.  This rewrite encodes every beneficial constant sparsely and
also shortens Slice/Pad coordinate vectors from four/eight entries to the two
spatial axes.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task233.onnx"
OUTPUT = Path(__file__).resolve().parent / "task233_sparse_spatial_axes.onnx"


def sparse_from_dense(tensor: onnx.TensorProto) -> onnx.SparseTensorProto:
    array = numpy_helper.to_array(tensor)
    flat = array.reshape(-1)
    indices = np.flatnonzero(flat).astype(np.int64)
    if not len(indices):
        # A zero-length values tensor is rejected by the competition parameter
        # scorer.  One explicitly stored zero still compresses any dense zero
        # tensor of length > 1 to a single charged parameter.
        indices = np.asarray([0], np.int64)
    values = flat[indices]
    return helper.make_sparse_tensor(
        numpy_helper.from_array(values, name=tensor.name),
        numpy_helper.from_array(indices, name=tensor.name + "_indices"),
        list(array.shape),
    )


def main() -> None:
    model = onnx.load(SOURCE)
    by_output = {out: node for node in model.graph.node for out in node.output}

    # Crop only the two spatial dimensions.  Batch/channel defaults are no
    # longer materialized in starts/ends/axes.
    by_output["crop_starts"].input[:] = ["brow", "bcol"]
    by_output["crop_ends"].input[:] = ["crop_erow", "crop_ecol"]
    by_output["black_crop"].input[3] = "spatial_axes"

    # Pad only H/W.  pads becomes [H_begin, W_begin, H_end, W_end].
    by_output["dynamic_pads"].input[:] = ["pad_zero2", "pad_h", "pad_w"]
    pad = by_output["grid30"]
    pad.input[:] = ["core", "dynamic_pads", "invalid_u8", "spatial_axes"]

    # Gather accepts INT32 indices, so reuse the already-live [0,1,2] offsets.
    by_output["source_row_counts"].input[1] = "offs3_i32"

    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([2, 3], np.int64), "spatial_axes"),
        numpy_helper.from_array(np.zeros(2, np.int64), "pad_zero2"),
    ])

    # Infer while constants are dense: ONNX's standalone shape inferencer does
    # not recover every sparse-initializer rank, whereas ORT does once complete
    # value_info is present.
    del model.graph.value_info[:]
    model.graph.value_info.extend([
        helper.make_tensor_value_info("black_crop", TensorProto.FLOAT, [1, 1, 3, 3]),
        helper.make_tensor_value_info("grid30", TensorProto.UINT8, [1, 1, 30, 30]),
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)

    used = {name for node in model.graph.node for name in node.input if name}
    dense = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    del model.graph.sparse_initializer[:]
    for tensor in dense:
        array = numpy_helper.to_array(tensor)
        zeros = int(array.size - np.count_nonzero(array))
        if array.size > 1 and zeros > 0:
            model.graph.sparse_initializer.append(sparse_from_dense(tensor))
        else:
            model.graph.initializer.append(tensor)

    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
