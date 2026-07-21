#!/usr/bin/env python3
"""Shrink task333 directional pools to the only row/column ever consumed."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v199_pool" / "task333.onnx"
OUT = Path(__file__).resolve().parent / "task333_selected_axis_pool.onnx"


def main() -> None:
    model = onnx.load(SRC)
    old = list(model.graph.node)
    by_output = {node.output[0]: node for node in old}

    conv = by_output["bar_f"]
    cast = by_output["bar"]
    pad = by_output["idx30"]
    equal = by_output["output"]

    nodes = [
        conv,
        cast,
        helper.make_node("MaxPool", ["bar"], ["rmax"],
                         kernel_shape=[1, 10], strides=[1, 1]),
        helper.make_node("MaxPool", ["bar"], ["cmax"],
                         kernel_shape=[10, 1], strides=[1, 1]),
        helper.make_node("Greater", ["rmax", "c99"], ["rbox"]),
        helper.make_node("Greater", ["cmax", "c99"], ["cbox"]),
        # The marker code 100 is the unique maximum, so these locate the only
        # row/column that the later Where nodes retain.
        helper.make_node("ArgMax", ["rmax"], ["ridx_raw"], axis=2, keepdims=0),
        helper.make_node("Reshape", ["ridx_raw", "idxshape"], ["ridx"]),
        helper.make_node("Gather", ["bar", "ridx"], ["barrow"], axis=2),
        helper.make_node("MaxPool", ["barrow"], ["cmL_row"],
                         kernel_shape=[1, 10], pads=[0, 9, 0, 0], strides=[1, 1]),
        helper.make_node("MaxPool", ["barrow"], ["cmR_row"],
                         kernel_shape=[1, 10], pads=[0, 0, 0, 9], strides=[1, 1]),
        helper.make_node("Min", ["cmL_row", "cmR_row"], ["Hmin_row"]),
        helper.make_node("ArgMax", ["cmax"], ["cidx_raw"], axis=3, keepdims=0),
        helper.make_node("Reshape", ["cidx_raw", "idxshape"], ["cidx"]),
        helper.make_node("Gather", ["bar", "cidx"], ["barcol"], axis=3),
        helper.make_node("MaxPool", ["barcol"], ["cmU_col"],
                         kernel_shape=[10, 1], pads=[9, 0, 0, 0], strides=[1, 1]),
        helper.make_node("MaxPool", ["barcol"], ["cmD_col"],
                         kernel_shape=[10, 1], pads=[0, 0, 9, 0], strides=[1, 1]),
        helper.make_node("Min", ["cmU_col", "cmD_col"], ["Vmin_col"]),
        # Broadcasting restores the 10x10 map only once per orientation.
        helper.make_node("Where", ["rbox", "Hmin_row", "z"], ["Hf"]),
        helper.make_node("Where", ["cbox", "Vmin_col", "z"], ["Vf"]),
        helper.make_node("Max", ["bar", "Hf", "Vf"], ["merged"]),
        pad,
        equal,
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([1], dtype=np.int64), name="idxshape")
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
