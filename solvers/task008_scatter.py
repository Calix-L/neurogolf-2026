#!/usr/bin/env python3
"""Compact task008 solver: scalar bbox routing followed by final ScatterND."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper, numpy_helper
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v86/task008.onnx"
OUT = Path(__file__).resolve().parent / "task008_scatter.onnx"


def main():
    src = onnx.load(SOURCE)
    # Keep only the scalar coordinate program required to produce these values.
    wanted = {"redrow", "redcol", "redbot", "redrt", "dr", "dc"}
    kept = []
    for node in reversed(src.graph.node):
        if any(o in wanted for o in node.output):
            kept.append(node)
            wanted.update(node.input)
    kept.reverse()

    # Absolute crop bounds for the red channel, all int32 vectors of length 1.
    kept += [
        helper.make_node("Concat", ["i0", "i2", "redrow", "redcol"], ["crop_starts32"], axis=0),
        helper.make_node("Add", ["redbot", "i1"], ["redbot1"]),
        helper.make_node("Add", ["redrt", "i1"], ["redrt1"]),
        helper.make_node("Concat", ["i1", "ch2e", "redbot1", "redrt1"], ["crop_ends32"], axis=0),
        helper.make_node("Cast", ["crop_starts32"], ["crop_starts"], to=TensorProto.INT64),
        helper.make_node("Cast", ["crop_ends32"], ["crop_ends"], to=TensorProto.INT64),
        helper.make_node("Slice", ["input", "crop_starts", "crop_ends", "ax0123"], ["redcrop"]),
        helper.make_node("NonZero", ["redcrop"], ["nz"]),
        helper.make_node("Transpose", ["nz"], ["local"], perm=[1, 0]),
        helper.make_node("Cast", ["crop_starts32"], ["offset"], to=TensorProto.INT64),
        helper.make_node("Add", ["local", "offset"], ["old_red"]),
        helper.make_node("Concat", ["i0", "i0", "dr", "dc"], ["delta32"], axis=0),
        helper.make_node("Cast", ["delta32"], ["delta"], to=TensorProto.INT64),
        helper.make_node("Add", ["old_red", "delta"], ["new_red"]),
        # Convert channel 2 coordinates into channel 0 coordinates.
        helper.make_node("Add", ["old_red", "to_bg"], ["old_bg"]),
        helper.make_node("Add", ["new_red", "to_bg"], ["new_bg"]),
        # Clear old red/new background first; set old background/new red last.
        helper.make_node("Concat", ["old_red", "new_bg", "old_bg", "new_red"], ["indices"], axis=0),
        helper.make_node("Gather", ["local", "gather_col0"], ["zeros2d"], axis=1),
        helper.make_node("Squeeze", ["zeros2d", "sq_axis"], ["zeros"]),
        helper.make_node("Cast", ["zeros"], ["zerosf"], to=TensorProto.FLOAT),
        helper.make_node("Add", ["zerosf", "f1"], ["ones"]),
        helper.make_node("Concat", ["zerosf", "zerosf", "ones", "ones"], ["updates"], axis=0),
        helper.make_node("ScatterND", ["input", "indices", "updates"], ["output"]),
    ]

    used = {x for n in kept for x in n.input}
    inits = [x for x in src.graph.initializer if x.name in used]
    inits += [
        numpy_helper.from_array(np.array([0, 1, 2, 3], np.int64), "ax0123"),
        numpy_helper.from_array(np.array([0, -2, 0, 0], np.int64), "to_bg"),
        numpy_helper.from_array(np.array([0], np.int64), "gather_col0"),
        numpy_helper.from_array(np.array([1], np.int64), "sq_axis"),
        numpy_helper.from_array(np.array(1, np.float32), "f1"),
    ]
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    graph = helper.make_graph(kept, "task008_scatter", [inp], [out], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=8)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
