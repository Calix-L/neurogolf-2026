#!/usr/bin/env python3
"""Exact nearest-marker pooling solver for task009.

The generator never places another marker on a segment that will be joined.
Thus a blank cell is filled horizontally (vertically) exactly when its nearest
markers on both sides have the same nonzero raw colour.  Coordinate-weighted
UINT8 MaxPool finds those nearest markers without a colour-channel expansion.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task009.onnx"
OUTPUT = Path(__file__).resolve().parent / "task009_nearest_pool.onnx"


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
    n.append(helper.make_node("Greater", ["cgrid_u8", "zero_u8"], ["marker_b"]))

    # Position occupies the high nibble, raw ARC colour the low nibble.
    n.append(helper.make_node("Add", ["cgrid_u8", "x_forward"], ["hleft_add"]))
    n.append(helper.make_node("Where", ["marker_b", "hleft_add", "zero_u8"], ["hleft_src"]))
    n.append(helper.make_node("Add", ["cgrid_u8", "x_reverse"], ["hright_add"]))
    n.append(helper.make_node("Where", ["marker_b", "hright_add", "zero_u8"], ["hright_src"]))
    n.append(helper.make_node("MaxPool", ["hleft_src"], ["hleft_code"], kernel_shape=[1, 10],
                              pads=[0, 9, 0, 0], strides=[1, 1]))
    n.append(helper.make_node("MaxPool", ["hright_src"], ["hright_code"], kernel_shape=[1, 10],
                              pads=[0, 0, 0, 9], strides=[1, 1]))
    n.append(helper.make_node("BitwiseAnd", ["hleft_code", "low_mask"], ["hleft_color"]))
    n.append(helper.make_node("BitwiseAnd", ["hright_code", "low_mask"], ["hright_color"]))
    n.append(helper.make_node("Equal", ["hleft_color", "hright_color"], ["heq"]))
    n.append(helper.make_node("Where", ["heq", "hleft_color", "zero_u8"], ["hfill"]))

    n.append(helper.make_node("Add", ["cgrid_u8", "y_forward"], ["vtop_add"]))
    n.append(helper.make_node("Where", ["marker_b", "vtop_add", "zero_u8"], ["vtop_src"]))
    n.append(helper.make_node("Add", ["cgrid_u8", "y_reverse"], ["vbottom_add"]))
    n.append(helper.make_node("Where", ["marker_b", "vbottom_add", "zero_u8"], ["vbottom_src"]))
    n.append(helper.make_node("MaxPool", ["vtop_src"], ["vtop_code"], kernel_shape=[10, 1],
                              pads=[9, 0, 0, 0], strides=[1, 1]))
    n.append(helper.make_node("MaxPool", ["vbottom_src"], ["vbottom_code"], kernel_shape=[10, 1],
                              pads=[0, 0, 9, 0], strides=[1, 1]))
    n.append(helper.make_node("BitwiseAnd", ["vtop_code", "low_mask"], ["vtop_color"]))
    n.append(helper.make_node("BitwiseAnd", ["vbottom_code", "low_mask"], ["vbottom_color"]))
    n.append(helper.make_node("Equal", ["vtop_color", "vbottom_color"], ["veq"]))
    n.append(helper.make_node("Where", ["veq", "vtop_color", "zero_u8"], ["vfill"]))
    n.append(helper.make_node("Max", ["hfill", "vfill", "cgrid_u8"], ["content_u8"]))

    n.append(helper.make_node("Where", ["valid_b", "content_u8", "u255"], ["content_grid"]))
    n.append(helper.make_node("Slice", ["input", "ls", "le", "la"], ["line_oh"]))
    n.append(helper.make_node("ArgMax", ["line_oh"], ["line_i64"], axis=1, keepdims=1))
    n.append(helper.make_node("Cast", ["line_i64"], ["line_u8"], to=TensorProto.UINT8))
    n.append(helper.make_node("Where", ["valid_b", "line_u8", "u255"], ["line_grid"]))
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
    n.append(helper.make_node("Equal", ["colormap", "all_color_ids"], ["output"]))

    keep = ["conv_w", "all_color_ids", "u255", "ls", "le", "la",
            "compact_pads_0", "pad_axes_3", "pad_axes_2"]
    inits = [old[x] for x in keep]
    forward = np.arange(10, dtype=np.uint8) * 16
    reverse = forward[::-1].copy()
    inits += [
        init(np.array(0, np.uint8), "zero_u8"),
        init(np.array(15, np.uint8), "low_mask"),
        init(forward.reshape(1, 1, 1, 10), "x_forward"),
        init(reverse.reshape(1, 1, 1, 10), "x_reverse"),
        init(forward.reshape(1, 1, 10, 1), "y_forward"),
        init(reverse.reshape(1, 1, 10, 1), "y_reverse"),
    ]
    graph = helper.make_graph(n, "task009_nearest_pool", list(source.graph.input),
                              list(source.graph.output), initializer=inits)
    model = helper.make_model(graph, opset_imports=list(source.opset_import),
                              ir_version=source.ir_version)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
