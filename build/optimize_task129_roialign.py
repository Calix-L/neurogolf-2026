#!/usr/bin/env python3
"""Search a RoiAlign final expansion for task129's 1x1 winner tensor."""
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SHAPE = [1, 10, 30, 30]


def build(path: Path, start: float, end: float) -> None:
    rois = numpy_helper.from_array(
        np.array([[start, start, end, end]], np.float32), "rois")
    batch = numpy_helper.from_array(np.array([0], np.int64), "batch_indices")
    nodes = [
        helper.make_node("GlobalAveragePool", ["input"], ["counts"]),
        helper.make_node("Hardmax", ["counts"], ["winner"], axis=1),
        helper.make_node(
            "RoiAlign", ["winner", "rois", "batch_indices"], ["output"],
            coordinate_transformation_mode="half_pixel", mode="avg",
            output_height=30, output_width=30, sampling_ratio=1,
            spatial_scale=1.0,
        ),
    ]
    graph = helper.make_graph(
        nodes, "task129_roialign",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, SHAPE)],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, SHAPE)],
        [rois, batch],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 16)], ir_version=10)
    onnx.save(model, path)


def main() -> None:
    probe = np.ones(SHAPE, np.float32)
    tmp = Path("/tmp/task129_roi_probe.onnx")
    for start in np.arange(-1.0, 1.01, 0.25):
        for end in np.arange(6.0, 15.01, 0.25):
            build(tmp, float(start), float(end))
            try:
                session = ort.InferenceSession(str(tmp), providers=["CPUExecutionProvider"])
                out = session.run(["output"], {"input": probe})[0]
            except Exception:
                continue
            mask = out[0, 0] > 0
            target = np.zeros((30, 30), bool)
            target[:3, :3] = True
            if np.array_equal(mask, target):
                dest = ROOT / "candidate_task129_roialign.onnx"
                build(dest, float(start), float(end))
                print("FOUND", start, end, dest)
                return
    print("no exact ROI mask found")


if __name__ == "__main__":
    main()
