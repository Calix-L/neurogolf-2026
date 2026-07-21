#!/usr/bin/env python3
"""Merge task003 recurrence and colour routing into one direct QLinearConv."""
from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def make_sparse(name: str, dense: np.ndarray) -> onnx.SparseTensorProto:
    coords = np.argwhere(dense != 0).astype(np.int64)
    vals = dense[tuple(coords.T)]
    return helper.make_sparse_tensor(
        numpy_helper.from_array(vals, name),
        numpy_helper.from_array(coords, name + "_indices"),
        dense.shape,
    )


def build(sparse: bool) -> onnx.ModelProto:
    src = onnx.load(ROOT / "tmp_v262_exact_rolling/task003.onnx")
    by_output = {o: n for n in src.graph.node for o in n.output}
    nodes = [by_output["one6_f"], by_output["one6"]]
    recurrence = np.asarray([-4, 2, 2, 6, 4, -2, -2, 10], np.int8)
    weight = np.zeros((10, 1, 8, 1), np.int8)
    weight[0, 0, :, 0] = -recurrence
    weight[2, 0, :, 0] = recurrence
    nodes.append(helper.make_node(
        "QLinearConv",
        ["one6", "half", "signed_zero_u8", "merged", "half", "zero_i8",
         "half", "output_zero_u8"],
        ["output"], kernel_shape=[8, 1], pads=[7, 0, 24, 27],
    ))
    del src.graph.node[:]
    src.graph.node.extend(nodes)
    used = {x for n in nodes for x in n.input}
    kept = [x for x in src.graph.initializer if x.name in used and x.name != "merged"]
    del src.graph.initializer[:]
    src.graph.initializer.extend(kept)
    if sparse:
        src.graph.sparse_initializer.append(make_sparse("merged", weight))
    else:
        src.graph.initializer.append(numpy_helper.from_array(weight, "merged"))
    src.graph.initializer.append(
        numpy_helper.from_array(np.asarray(0, np.uint8), "output_zero_u8")
    )
    src.graph.output[0].type.tensor_type.elem_type = TensorProto.UINT8
    del src.graph.value_info[:]
    onnx.checker.check_model(src, full_check=True)
    return onnx.shape_inference.infer_shapes(src, strict_mode=True)


if __name__ == "__main__":
    HERE.mkdir(exist_ok=True)
    for sparse in (False, True):
        try:
            m = build(sparse)
            p = HERE / ("task003_sparse_merge.onnx" if sparse else "task003_dense_merge.onnx")
            onnx.save(m, p)
            print(p)
        except Exception as exc:
            print("sparse" if sparse else "dense", type(exc).__name__, exc)
