#!/usr/bin/env python3
"""Lower-memory packed-row variants for task077.

The exact radius-2 dilation identity is
  b = (x | x<<1) | ((x | x<<1)<<1)
  dilate2(x) = b | b>>2
which uses six scored UINT32 tensors instead of eight.  Radius-3/two-round
and radius-6/one-round candidates test whether the legal candidate gate makes
larger propagation steps equivalent on the active generator distribution.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent


def build(radius: int | tuple[int, ...], rounds: int, output: Path,
          vertical_starts: tuple[int, ...] = (0, 1, 3, 4),
          ungated_rounds: tuple[int, ...] = ()) -> None:
    nodes, inits = [], []
    counter = 0

    def node(op, inputs, prefix, **attrs):
        nonlocal counter
        name = f"{prefix}_{counter}"
        counter += 1
        nodes.append(helper.make_node(op, inputs, [name], name=name, **attrs))
        return name

    def init(name, value):
        inits.append(numpy_helper.from_array(np.asarray(value), name=name))
        return name

    pack_w = np.zeros((1, 10, 1, 21), np.float32)
    pack_w[0, 2, 0] = np.asarray([1 << col for col in range(21)], np.float32)
    init("pack_w", pack_w)
    packed = node("Conv", ["input", "pack_w"], "pack", kernel_shape=[1, 21],
                  strides=[1, 21], pads=[0, 0, -10, 0])
    red = node("Cast", [packed], "red", to=TensorProto.UINT32)

    init("row_axis", np.asarray([2], np.int64))
    init("row_pad1", np.asarray([1, 1], np.int64))
    init("row_pad2", np.asarray([2, 2], np.int64))
    for value in (0, 1, 2, 3, 4, 20, 21, 22, 23, 24):
        init(f"i{value}", np.asarray([value], np.int64))

    def bor(values, prefix):
        result = values[0]
        for index, value in enumerate(values[1:]):
            result = node("BitwiseOr", [result, value], f"{prefix}{index}")
        return result

    red_pad2 = node("Pad", [red, "row_pad2", "", "row_axis"], "redpad")
    views = [
        node("Slice", [red_pad2, f"i{start}", f"i{start + 20}", "row_axis"],
             f"v{start}")
        for start in vertical_starts
    ]
    vertical = bor([red] + views, "vor")
    init("sh1", np.asarray(1, np.uint32))
    left = node("BitShift", [vertical, "sh1"], "vl", direction="LEFT")
    right = node("BitShift", [vertical, "sh1"], "vr", direction="RIGHT")
    between = node("BitwiseAnd", [left, right], "vbetween")
    gate = node("BitwiseOr", [vertical, between], "gate")

    def directional_run(value, width, direction, prefix):
        """OR shifts 0..width using binary doubling."""
        result, covered, step = value, 0, 1
        while covered < width:
            shift = min(step, width - covered)
            shift_name = f"shift_{shift}"
            if not any(x.name == shift_name for x in inits):
                init(shift_name, np.asarray(shift, np.uint32))
            moved = node("BitShift", [result, shift_name], f"{prefix}s{shift}",
                         direction=direction)
            result = node("BitwiseOr", [result, moved], f"{prefix}o{shift}")
            covered += shift
            step *= 2
        return result

    def dilate(value, amount, prefix):
        # A forward run 0..amount, union its amount-shifted reflection.
        forward = directional_run(value, amount, "LEFT", prefix + "f")
        shift_name = f"shift_{amount}"
        if not any(x.name == shift_name for x in inits):
            init(shift_name, np.asarray(amount, np.uint32))
        back = node("BitShift", [forward, shift_name], prefix + "back",
                    direction="RIGHT")
        return node("BitwiseOr", [forward, back], prefix + "sym")

    radii = (radius,) * rounds if isinstance(radius, int) else radius
    state = red
    for index, step_radius in enumerate(radii):
        spread = dilate(state, step_radius, f"h{index}")
        state = spread if index in ungated_rounds else node(
            "BitwiseAnd", [spread, gate], f"state{index}")

    state_pad = node("Pad", [state, "row_pad1", "", "row_axis"], "statepad")
    down = node("Slice", [state_pad, "i0", "i20", "row_axis"], "down")
    up = node("Slice", [state_pad, "i2", "i22", "row_axis"], "up")
    bridge = node("BitwiseAnd", [up, down], "bridge")
    support = node("BitwiseOr", [state, bridge], "support")
    fill = node("BitwiseXor", [support, red], "fill")

    init("sh8", np.asarray(8, np.uint32))
    init("sh16", np.asarray(16, np.uint32))
    init("pow8", np.asarray([1 << bit for bit in range(8)], np.uint8)
         .reshape(1, 1, 1, 8))
    init("pow5", np.asarray([1 << bit for bit in range(5)], np.uint8)
         .reshape(1, 1, 1, 5))
    chunks = []
    for index, shift in enumerate((0, 8, 16)):
        word = fill
        if shift:
            word = node("BitShift", [fill, "sh8" if shift == 8 else "sh16"],
                        f"ush{shift}", direction="RIGHT")
        narrow = node("Cast", [word], f"u8{index}", to=TensorProto.UINT8)
        bits = node("BitwiseAnd", [narrow, "pow8" if index < 2 else "pow5"],
                    f"bits{index}")
        chunks.append(node("Cast", [bits], f"bool{index}", to=TensorProto.BOOL))
    core = node("Concat", chunks, "core", axis=3)
    init("output_pads", np.asarray([0, 0, 10, 9], np.int64))
    init("spatial_axes", np.asarray([2, 3], np.int64))
    full = node("Pad", [core, "output_pads", "", "spatial_axes"], "full")
    paint = np.zeros((1, 10, 1, 1), np.float32)
    paint[:, 4] = 1
    init("paint4", paint)
    nodes.append(helper.make_node("Where", [full, "paint4", "input"], ["output"],
                                  name="output"))

    graph = helper.make_graph(
        nodes, f"task077_row_bitset_{radius}x{rounds}",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 21)],
                              ir_version=10)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, output)


if __name__ == "__main__":
    for radius, rounds, label in ((2, 3, "r2x3"), (3, 2, "r3x2"),
                                  (6, 1, "r6x1"), ((3, 2), 2, "r3r2"),
                                  ((2, 3), 2, "r2r3"),
                                  ((1, 2, 3), 3, "r1r2r3"),
                                  ((1, 3, 2), 3, "r1r3r2"),
                                  ((2, 1, 3), 3, "r2r1r3"),
                                  ((2, 3, 1), 3, "r2r3r1"),
                                  ((3, 1, 2), 3, "r3r1r2"),
                                  ((3, 2, 1), 3, "r3r2r1")):
        path = HERE / f"task077_row_bitset_{label}.onnx"
        build(radius, rounds, path)
        print(path)
    for starts, label in (((1, 3, 4), "drop_m2"), ((0, 1, 3), "drop_p2"),
                          ((1, 3), "radius1"), ((0, 1, 4), "drop_p1"),
                          ((0, 3, 4), "drop_m1")):
        path = HERE / f"task077_row_bitset_r2x3_{label}.onnx"
        build(2, 3, path, vertical_starts=starts)
        print(path)
    for rounds_to_skip, label in (((0,), "nogate0"), ((1,), "nogate1"),
                                  ((2,), "nogate2")):
        path = HERE / f"task077_row_bitset_r2x3_{label}.onnx"
        build(2, 3, path, ungated_rounds=rounds_to_skip)
        print(path)
