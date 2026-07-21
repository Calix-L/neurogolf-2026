#!/usr/bin/env python3
"""Probe whether any task158 transform channel is redundant."""

from pathlib import Path
import sys

import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent


def replace(graph, name, values):
    old = next(item for item in graph.initializer if item.name == name)
    index = list(graph.initializer).index(old)
    del graph.initializer[index]
    graph.initializer.insert(index, numpy_helper.from_array(values.copy(), name))


def main():
    drop = int(sys.argv[1])
    keep = [index for index in range(4) if index != drop]
    model = onnx.load(HERE / "task158_tail_anchor_fold.onnx")
    graph = model.graph
    tensors = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    for mag in (1, 2, 3):
        replace(graph, f"w_pair{mag}", tensors[f"w_pair{mag}"][keep])
        replace(graph, f"b_pair{mag}", tensors[f"b_pair{mag}"][keep])
    replace(graph, "stamp_idx1", tensors["stamp_idx1"][:, keep])
    del graph.value_info[:]
    graph.value_info.append(
        onnx.helper.make_tensor_value_info("_fold_patch", onnx.TensorProto.UINT8,
                                           [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / f"task158_drop_orientation_{drop}.onnx"
    onnx.save(model, target)
    print(target)


if __name__ == "__main__":
    main()
