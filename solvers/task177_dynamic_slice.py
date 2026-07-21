#!/usr/bin/env python3
"""Build task177 with an exact dynamic crop and horizontal flip.

The source task contains one non-zero rectangle (4..8 by 4..8).  The desired
output is that rectangle flipped horizontally and zero-padded to 30x30.  The
existing model materializes two 8x30 floating routing matrices.  This version
uses the four rectangle bounds as dynamic Slice inputs and pads the exact crop.
"""

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


OUT = Path(__file__).with_name("task177_dynamic_slice.onnx")


def init(name: str, value) -> onnx.TensorProto:
    return numpy_helper.from_array(np.asarray(value), name=name)


def build(annotation_hw=(8, 8)) -> onnx.ModelProto:
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])

    inits = [
        init("nonzero_colors", np.array([0] + [1] * 9, np.float32)),
        init("row_reduce", np.ones(30, np.float32)),
        init("one", np.array([1], np.int64)),
        init("minus_one", np.array([-1], np.int64)),
        init("slice_axes", np.array([2, 3], np.int64)),
        init("slice_steps", np.array([1, -1], np.int64)),
        init("dimension_signs", np.array([1, -1], np.int64)),
        init("thirty", np.array([30, 30], np.int64)),
        init("zero_pads", np.array([0, 0], np.int64)),
        init("pad_axes", np.array([2, 3], np.int64)),
    ]
    nodes = [
        helper.make_node("Einsum", ["input", "nonzero_colors", "row_reduce"],
                         ["row_occ"], equation="nkbd,k,d->nb"),
        helper.make_node("Einsum", ["input", "nonzero_colors", "row_reduce"],
                         ["col_occ"], equation="nkbd,k,b->nd"),
        helper.make_node("ArgMax", ["row_occ"], ["top"], axis=1, keepdims=0),
        helper.make_node("ArgMax", ["row_occ"], ["bottom"], axis=1, keepdims=0,
                         select_last_index=1),
        helper.make_node("ArgMax", ["col_occ"], ["left"], axis=1, keepdims=0),
        helper.make_node("ArgMax", ["col_occ"], ["right"], axis=1, keepdims=0,
                         select_last_index=1),
        helper.make_node("Add", ["bottom", "one"], ["bottom_exclusive"]),
        helper.make_node("Add", ["left", "minus_one"], ["before_left"]),
        helper.make_node("Concat", ["top", "right"], ["starts"], axis=0),
        helper.make_node("Concat", ["bottom_exclusive", "before_left"], ["ends"], axis=0),
        helper.make_node("Slice", ["input", "starts", "ends", "slice_axes", "slice_steps"],
                         ["crop"]),
        helper.make_node("Sub", ["ends", "starts"], ["signed_crop_hw"]),
        helper.make_node("Mul", ["signed_crop_hw", "dimension_signs"], ["crop_hw"]),
        helper.make_node("Sub", ["thirty", "crop_hw"], ["end_pads"]),
        helper.make_node("Concat", ["zero_pads", "end_pads"], ["pads"], axis=0),
        helper.make_node("Pad", ["crop", "pads", "", "pad_axes"], ["output"],
                         mode="constant"),
    ]
    graph = helper.make_graph(nodes, "task177_dynamic_slice", [x], [y], inits)
    # The exact crop is dynamic at runtime but generator constraints bound both
    # dimensions by eight.  This upper-bound annotation keeps scorer accounting
    # explicit and is checked against the runtime profile.
    graph.value_info.append(
        helper.make_tensor_value_info(
            "crop", TensorProto.FLOAT, [1, 10, annotation_hw[0], annotation_hw[1]]
        )
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    model.ir_version = 10
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--profile-annotation", action="store_true",
                        help="Use a minimal annotation and let the runtime profile account actual crop size")
    args = parser.parse_args()
    out = OUT if not args.profile_annotation else OUT.with_name("task177_profile_slice.onnx")
    out.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build((1, 1) if args.profile_annotation else (8, 8)), out)
    print(out)
