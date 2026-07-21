#!/usr/bin/env python3
"""Exact task009 solver using four dynamically packed 2-bit counters.

The official generator uses at most four content colours and places at most
two markers of any colour on a row or column.  Packing the colours into the
low bit of four 2-bit lanes lets UINT8 CumSum preserve independent counts.
At a blank cell between a matching pair, the inclusive prefix and suffix both
contain the same low lane bit; their bitwise intersection is therefore the
required fill colour.  Original markers are ORed back afterwards.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task009.onnx"
OUTPUT = Path(__file__).resolve().parent / "task009_cumsum_u8.onnx"


def init(value, name):
    return numpy_helper.from_array(np.asarray(value), name)


def main() -> None:
    source = onnx.load(SOURCE)
    old = {x.name: x for x in source.graph.initializer}
    n = []

    n.append(helper.make_node("Conv", ["input", "conv_w"], ["cgridV"],
                              kernel_shape=[1, 1], strides=[3, 3]))
    n.append(helper.make_node("Cast", ["cgridV"], ["cgrid_u8"], to=TensorProto.UINT8))
    n.append(helper.make_node("Cast", ["cgridV"], ["valid_b"], to=TensorProto.BOOL))

    current = "cgrid_u8"
    maxima = []
    for index in range(4):
        maximum = f"top{index + 1}"
        n.append(helper.make_node("ReduceMax", [current, "logical_axes"], [maximum],
                                  keepdims=0))
        maxima.append(maximum)
        if index != 3:
            equal = f"top_eq{index + 1}"
            remainder = f"top_rem{index + 1}"
            n.append(helper.make_node("Equal", [current, maximum], [equal]))
            n.append(helper.make_node("Where", [equal, "zero_u8", current], [remainder]))
            current = remainder
    n.append(helper.make_node("Concat", maxima, ["selected14"], axis=1))
    n.append(helper.make_node("Reshape", ["selected14", "shape4"], ["selected4"]))
    n.append(helper.make_node("Greater", ["selected4", "zero_u8"], ["selected_valid"]))
    n.append(helper.make_node("Where", ["selected_valid", "lane_codes", "zero_u8"],
                              ["updates4"]))
    n.append(helper.make_node("Cast", ["selected4"], ["selected_i32"], to=TensorProto.INT32))
    n.append(helper.make_node("ScatterElements", ["zero10", "selected_i32", "updates4"],
                              ["depth_vec"], axis=0))
    n.append(helper.make_node("Cast", ["cgrid_u8"], ["cgrid_i32"], to=TensorProto.INT32))
    n.append(helper.make_node("Gather", ["depth_vec", "cgrid_i32"], ["fg"], axis=0))

    # Inclusive prefix and suffix counts.  Two-bit lanes prevent the only
    # possible duplicate count (two) from carrying into another colour.
    n.append(helper.make_node("CumSum", ["fg", "axis_w"], ["hpre"]))
    n.append(helper.make_node("ReduceSum", ["fg", "axis_w1"], ["htotal"], keepdims=1))
    n.append(helper.make_node("Sub", ["htotal", "hpre"], ["hafter"]))
    n.append(helper.make_node("Add", ["hafter", "fg"], ["hsuf"]))
    n.append(helper.make_node("BitwiseAnd", ["hpre", "hsuf"], ["hfill_raw"]))
    n.append(helper.make_node("BitwiseAnd", ["hfill_raw", "lane_mask"], ["hfill"]))

    n.append(helper.make_node("CumSum", ["fg", "axis_h"], ["vpre"]))
    n.append(helper.make_node("ReduceSum", ["fg", "axis_h1"], ["vtotal"], keepdims=1))
    n.append(helper.make_node("Sub", ["vtotal", "vpre"], ["vafter"]))
    n.append(helper.make_node("Add", ["vafter", "fg"], ["vsuf"]))
    n.append(helper.make_node("BitwiseAnd", ["vpre", "vsuf"], ["vfill_raw"]))
    n.append(helper.make_node("BitwiseAnd", ["vfill_raw", "lane_mask"], ["vfill"]))
    n.append(helper.make_node("BitwiseOr", ["hfill", "vfill"], ["joined"]))
    n.append(helper.make_node("BitwiseOr", ["joined", "fg"], ["filled"]))

    n.append(helper.make_node("Where", ["valid_b", "filled", "u255"], ["content_grid"]))
    n.append(helper.make_node("Slice", ["input", "ls", "le", "la"], ["line_oh"]))
    n.append(helper.make_node("ArgMax", ["line_oh"], ["line_idx"], axis=1, keepdims=0))
    n.append(helper.make_node("Gather", ["depth_vec", "line_idx"], ["line_code"], axis=0))
    n.append(helper.make_node("Where", ["valid_b", "line_code", "u255"], ["line_grid"]))
    n.append(helper.make_node("Pad", ["line_grid", "compact_pads_0", "u255", "pad_axes_3"],
                              ["v_sep"], mode="constant"))
    n.append(helper.make_node("Pad", ["line_grid", "compact_pads_0", "u255", "pad_axes_2"],
                              ["h_sep"], mode="constant"))
    n.append(helper.make_node("Max", ["v_sep", "h_sep"], ["x_sep"]))
    n.append(helper.make_node("Concat", ["content_grid", "content_grid", "v_sep",
                                           "content_grid", "content_grid", "v_sep",
                                           "h_sep", "h_sep", "x_sep"], ["blocks"], axis=1))
    n.append(helper.make_node("DepthToSpace", ["blocks"], ["colormap"],
                              blocksize=3, mode="DCR"))
    n.append(helper.make_node("Reshape", ["depth_vec", "shape_ch"], ["depth_ch"]))
    n.append(helper.make_node("Equal", ["colormap", "depth_ch"], ["output"]))

    keep = ["conv_w", "ls", "le", "la", "compact_pads_0", "pad_axes_3", "pad_axes_2"]
    inits = [old[x] for x in keep]
    inits += [
        init(np.array([2, 3], np.int64), "logical_axes"),
        init(np.array(0, np.uint8), "zero_u8"),
        init(np.array([4], np.int64), "shape4"),
        init(np.array([1, 4, 16, 64], np.uint8), "lane_codes"),
        init(np.zeros(10, np.uint8), "zero10"),
        init(np.array(85, np.uint8), "lane_mask"),
        init(np.array(3, np.int32), "axis_w"),
        init(np.array([3], np.int64), "axis_w1"),
        init(np.array(2, np.int32), "axis_h"),
        init(np.array([2], np.int64), "axis_h1"),
        init(np.array(255, np.uint8), "u255"),
        init(np.array([1, 10, 1, 1], np.int64), "shape_ch"),
    ]
    graph = helper.make_graph(n, "task009_cumsum_u8", list(source.graph.input),
                              list(source.graph.output), initializer=inits)
    model = helper.make_model(graph, opset_imports=list(source.opset_import),
                              ir_version=source.ir_version)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
