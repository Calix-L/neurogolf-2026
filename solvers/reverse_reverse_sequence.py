#!/usr/bin/env python3
"""Build compact variable-size horizontal/vertical flips for tasks 150/155."""

from pathlib import Path

import onnx
import numpy as np
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent


def build(task: int, time_axis: int) -> Path:
    nodes = [
        helper.make_node(
            "ReduceL2", ["input"], ["side_f"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Cast", ["side_f"], ["side_i64"], to=TensorProto.INT64),
        helper.make_node(
            "ReverseSequence", ["input", "side_i64"], ["output"],
            batch_axis=0, time_axis=time_axis),
    ]
    graph = helper.make_graph(
        nodes, f"task{task:03d}_reverse_sequence",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    path = HERE / f"task{task:03d}_reverse_sequence.onnx"
    onnx.save(model, path)
    return path


def build_slice(task: int, axis: int) -> Path:
    nodes = [
        helper.make_node(
            "ReduceL2", ["input"], ["side_f"], axes=[1, 2, 3], keepdims=0),
        helper.make_node("Cast", ["side_f"], ["side_i32"], to=TensorProto.INT32),
        helper.make_node(
            "Shrink", ["side_i32"], ["start_i32"], bias=1.0, lambd=0.5),
        helper.make_node(
            "Shrink", ["start_i32"], ["limit_i32"], bias=30.0, lambd=0.5),
        helper.make_node(
            "Slice", ["input", "start_i32", "limit_i32", "slice_axis", "neg_one"],
            ["output"]),
    ]
    graph = helper.make_graph(
        nodes, f"task{task:03d}_dynamic_slice",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [numpy_helper.from_array(np.asarray([axis], np.int32), "slice_axis"),
         numpy_helper.from_array(np.asarray([-1], np.int32), "neg_one")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    path = HERE / f"task{task:03d}_dynamic_slice.onnx"
    onnx.save(model, path)
    return path


def build_roi(task: int, horizontal: bool) -> Path:
    if horizontal:
        roi_inputs = ["rev_start", "identity_start", "rev_end", "identity_end"]
    else:
        roi_inputs = ["identity_start", "rev_start", "identity_end", "rev_end"]
    nodes = [
        helper.make_node(
            "ReduceL2", ["input"], ["side_f"], axes=[1, 2, 3], keepdims=0),
        helper.make_node(
            "Shrink", ["side_f"], ["rev_start"], bias=0.0, lambd=0.0),
        helper.make_node(
            "Shrink", ["rev_start"], ["rev_end"], bias=30.0, lambd=0.0),
        helper.make_node("Concat", roi_inputs, ["roi"], axis=0),
        helper.make_node(
            "RoiAlign", ["input", "roi_2d", "batch_index"], ["output"],
            coordinate_transformation_mode="half_pixel", mode="avg",
            output_height=30, output_width=30, sampling_ratio=1,
            spatial_scale=1.0),
    ]
    # RoiAlign wants [num_rois, 4], while the cheap Concat above yields [4].
    nodes.insert(4, helper.make_node("Unsqueeze", ["roi", "axis0"], ["roi_2d"]))
    graph = helper.make_graph(
        nodes, f"task{task:03d}_reverse_roi",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT,
                                       [1, 10, 30, 30])],
        [numpy_helper.from_array(np.asarray([0.0], np.float32), "identity_start"),
         numpy_helper.from_array(np.asarray([30.0], np.float32), "identity_end"),
         numpy_helper.from_array(np.asarray([0], np.int64), "batch_index"),
         numpy_helper.from_array(np.asarray([0], np.int64), "axis0")],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    model.ir_version = 8
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    path = HERE / f"task{task:03d}_reverse_roi.onnx"
    onnx.save(model, path)
    return path


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    print(build(150, 3))
    print(build(155, 2))
    print(build_slice(150, 3))
    print(build_slice(155, 2))
    print(build_roi(150, True))
    print(build_roi(155, False))
