#!/usr/bin/env python3
"""Reuse the negated match kernel as the paint kernel for task191."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v182_pool" / "task191.onnx"
OUT = Path(__file__).resolve().parent / "task191_reuse_neg_kernel.onnx"


def init(name, value):
    return numpy_helper.from_array(np.asarray(value), name=name)


def build():
    m = onnx.load(SRC)
    old = {n.output[0]: n for n in m.graph.node}

    # Keep the geometry/reference extraction through the FP16 motif sum.
    nodes = list(m.graph.node[:28])
    nodes += [
        # motif is quantized as 0/2, so two_total=4*N.  The desired INT32
        # bias at x_scale=.5 is 4*N-2.
        helper.make_node("Sub", ["two_total_f16", "two_f16_bias"], ["bias_neg_f16"]),
        helper.make_node("Cast", ["bias_neg_f16"], ["bias_neg_q"], to=TensorProto.INT32),
        helper.make_node("Expand", ["bias_neg_q", "conv_bias_i32_q_shape"], ["conv_bias_i32_q"]),
        # motif is 0/2, hence 60*rect-31*motif gives +60/-2.
        helper.make_node("Cast", ["rect"], ["rect_i8"], to=TensorProto.INT8),
        helper.make_node("Mul", ["rect_i8", "sixty_i8"], ["sixty_rect"]),
        helper.make_node("Cast", ["motif"], ["motif_i8"], to=TensorProto.INT8),
        helper.make_node("Mul", ["motif_i8", "neg_thirtyone_i8"], ["neg_sixtytwo_motif"]),
        helper.make_node("Add", ["sixty_rect", "neg_sixtytwo_motif"], ["valid_small"]),
        # Same six D4 representatives as the source model.
        helper.make_node("Slice", ["valid_small", "step_neg1", "ends_neg6", "axes_neg2", "step_neg1"], ["v_fV"]),
        helper.make_node("Slice", ["valid_small", "flip_steps", "flip_ends", "_v_110", "flip_steps"], ["_v_112"]),
        helper.make_node("Transpose", ["valid_small"], ["v_T"], perm=[0, 1, 3, 2]),
        helper.make_node("Slice", ["v_T", "step_neg1", "ends_neg6", "axes_neg2", "step_neg1"], ["v_Ta"]),
        helper.make_node("Slice", ["v_T", "step_neg1", "ends_neg6", "step_neg1", "step_neg1"], ["v_Tb"]),
        helper.make_node("Concat", ["valid_small", "v_Ta", "_v_112", "v_Tb", "v_fV", "v_T"], ["validity_kernel"], axis=0),
        helper.make_node(
            "QLinearConv",
            ["yellow", "yellow_scale", "task191_zero_u8", "validity_kernel",
             "task191_q_scale", "task191_zero_i8", "task191_q_scale", "zp255_u8",
             "conv_bias_i32_q"],
            ["valid_u8_q"], group=1, kernel_shape=[5, 5], pads=[2, 2, 2, 2], strides=[1, 1]),
        # A match has activation -1 relative to zp=255.  The negated kernel
        # therefore produces negative paint on exclusion/border cells.
        helper.make_node("Slice", ["validity_kernel", "flip_steps", "flip_ends", "flip_axes", "flip_steps"], ["paint_kernel_flipped"]),
        helper.make_node("Transpose", ["paint_kernel_flipped"], ["paint_kernel"], perm=[1, 0, 2, 3]),
        helper.make_node(
            "QLinearConv",
            ["valid_u8_q", "task191_q_scale", "zp255_u8", "paint_kernel",
             "task191_q_scale", "task191_zero_i8", "paint_scale60", "zp1_u8"],
            ["paint_u8_q"], kernel_shape=[5, 5], pads=[2, 2, 2, 2]),
        helper.make_node("Max", ["paint_u8_q", "yellow"], ["color"]),
        old["color_30"],
        old["output"],
    ]

    # Quantize the binary yellow plane as 0/2.  This makes Max decode the
    # three states: blue=0, background=1, yellow=2.
    nodes[1] = helper.make_node(
        "QuantizeLinear", ["yellow_f32", "yellow_scale", "task191_zero_u8"], ["yellow"])

    keep = {
        "one_i64", "range5", "step_neg1", "ends_neg6", "axes_neg2", "st_y", "en_y", "axes123",
        "task191_q_scale", "task191_zero_u8", "task191_zero_i8", "flip_ends", "flip_axes", "flip_steps",
        "_v_110", "conv_bias_i32_q_shape", "blue_sel_f32", "sent10_i8", "v132_axes_191_rect",
        "pad18_pads_62_35", "small_pad_25_row_max", "one_f16_bias", "two_f16_bias",
    }
    inits = [x for x in m.graph.initializer if x.name in keep]
    inits += [
        init("yellow_scale", np.float32(0.5)),
        init("zp255_u8", np.uint8(255)),
        init("zp1_u8", np.uint8(1)),
        init("paint_scale60", np.float32(60.0)),
        init("sixty_i8", np.int8(60)),
        init("neg_thirtyone_i8", np.int8(-31)),
        init("col_idx_i8", np.asarray([1, 0, 3, 4, 2, 5, 6, 7, 8, 9], dtype=np.uint8).reshape(1, 10, 1, 1)),
    ]
    del m.graph.node[:]
    m.graph.node.extend(nodes)
    del m.graph.initializer[:]
    m.graph.initializer.extend(inits)
    del m.graph.value_info[:]
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, OUT)
    print(OUT)


if __name__ == "__main__":
    build()
