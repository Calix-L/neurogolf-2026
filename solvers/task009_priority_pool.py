#!/usr/bin/env python3
"""Build a compact priority-pool approximation for task009.

Each non-grid colour is dynamically encoded as a distinct UINT8 bit.  Four
asymmetric MaxPools cheaply summarize the highest-priority colour on either
side of every logical cell.  Matching summaries imply a connection.  This is
not algebraically identical to set-valued propagation when unrelated higher
priority markers shadow a lower-priority pair, so the artifact is intended for
explicit fixed/fresh risk measurement rather than silent promotion.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task009.onnx"
OUTPUT = Path(__file__).resolve().parent / "task009_priority_pool.onnx"


def init(array, name):
    return numpy_helper.from_array(np.asarray(array), name)


def main() -> None:
    source = onnx.load(SOURCE)
    old = {x.name: x for x in source.graph.initializer}

    # Row lc maps raw ARC colours to eight distinct bit values, reserving 255
    # for the grid-line colour and 0 for background.  Padding uses 255 so the
    # renderer's Max keeps a location invalid if either logical axis is out of
    # bounds.
    table = np.zeros((10, 10), dtype=np.uint8)
    for lc in range(1, 10):
        bit = 1
        for colour in range(1, 10):
            if colour == lc:
                table[lc, colour] = 254
            else:
                table[lc, colour] = bit
                bit <<= 1

    n = []
    n.append(helper.make_node("Conv", ["input", "conv_w"], ["cgridV"],
                              kernel_shape=[1, 1], strides=[3, 3]))
    n.append(helper.make_node("Cast", ["cgridV"], ["cgrid_u8"], to=TensorProto.UINT8))
    n.append(helper.make_node("Cast", ["cgridV"], ["valid_b"], to=TensorProto.BOOL))

    n.append(helper.make_node("Slice", ["input", "ls", "le", "la"], ["line_oh"]))
    n.append(helper.make_node("ArgMax", ["line_oh"], ["line_idx"], axis=1, keepdims=0))
    n.append(helper.make_node("Gather", ["color_table", "line_idx"], ["depth_row"], axis=0))
    n.append(helper.make_node("Reshape", ["depth_row", "shape10"], ["depth_vec"]))
    n.append(helper.make_node("Cast", ["cgrid_u8"], ["cgrid_i32"], to=TensorProto.INT32))
    n.append(helper.make_node("Gather", ["depth_vec", "cgrid_i32"], ["fg"], axis=0))

    n.append(helper.make_node("MaxPool", ["fg"], ["left"], kernel_shape=[1, 10],
                              pads=[0, 9, 0, 0], strides=[1, 1]))
    n.append(helper.make_node("MaxPool", ["fg"], ["right"], kernel_shape=[1, 10],
                              pads=[0, 0, 0, 9], strides=[1, 1]))
    n.append(helper.make_node("BitwiseAnd", ["left", "right"], ["hfill"]))
    n.append(helper.make_node("MaxPool", ["fg"], ["top"], kernel_shape=[10, 1],
                              pads=[9, 0, 0, 0], strides=[1, 1]))
    n.append(helper.make_node("MaxPool", ["fg"], ["bottom"], kernel_shape=[10, 1],
                              pads=[0, 0, 9, 0], strides=[1, 1]))
    n.append(helper.make_node("BitwiseAnd", ["top", "bottom"], ["vfill"]))
    n.append(helper.make_node("BitwiseOr", ["hfill", "vfill"], ["joined"]))
    n.append(helper.make_node("BitwiseOr", ["joined", "fg"], ["filled"]))

    n.append(helper.make_node("Where", ["valid_b", "filled", "u255"], ["content_grid"]))
    n.append(helper.make_node("Where", ["valid_b", "u254", "u255"], ["line_grid"]))
    n.append(helper.make_node("Pad", ["line_grid", "compact_pads_0", "u255", "pad_axes_3"],
                              ["v_sep"], mode="constant"))
    n.append(helper.make_node("Pad", ["line_grid", "compact_pads_0", "u255", "pad_axes_2"],
                              ["h_sep"], mode="constant"))
    n.append(helper.make_node("Max", ["v_sep", "h_sep"], ["x_sep"]))
    n.append(helper.make_node("Concat", ["content_grid", "content_grid", "v_sep",
                                           "content_grid", "content_grid", "v_sep",
                                           "h_sep", "h_sep", "x_sep"], ["blocks"], axis=1))
    n.append(helper.make_node("DepthToSpace", ["blocks"], ["colormap"], blocksize=3, mode="DCR"))
    n.append(helper.make_node("Reshape", ["depth_vec", "shape_ch"], ["depth_ch"]))
    n.append(helper.make_node("Equal", ["colormap", "depth_ch"], ["output"]))

    keep = ["conv_w", "ls", "le", "la", "compact_pads_0", "pad_axes_3", "pad_axes_2"]
    inits = [old[x] for x in keep]
    inits += [
        init(table, "color_table"),
        init(np.array([10], np.int64), "shape10"),
        init(np.array([1, 10, 1, 1], np.int64), "shape_ch"),
        init(np.array(254, np.uint8), "u254"),
        init(np.array(255, np.uint8), "u255"),
    ]

    graph = helper.make_graph(n, "task009_priority_pool", list(source.graph.input),
                              list(source.graph.output), initializer=inits)
    model = helper.make_model(graph, opset_imports=list(source.opset_import),
                              ir_version=source.ir_version)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
