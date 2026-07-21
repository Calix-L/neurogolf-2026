#!/usr/bin/env python3
"""Probe attribute-only legacy Upsample models for task223/task307."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


OUT = Path("probe_zero_cost_upsample")
OUT.mkdir(exist_ok=True)
for task, scale in ((223, 3.0), (307, 2.0)):
    for opset in (1, 7, 8):
        attrs = {"mode": "nearest"}
        if opset == 1:
            attrs.update(height_scale=scale, width_scale=scale)
        else:
            attrs.update(scales=[1.0, 1.0, scale, scale])
        node = helper.make_node("Upsample", ["input"], ["output"], **attrs)
        graph = helper.make_graph(
            [node], f"task{task}_upsample_v{opset}",
            [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
            [helper.make_tensor_value_info(
                "output", TensorProto.FLOAT,
                [1, 10, int(30 * scale), int(30 * scale)],
            )],
        )
        model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
        model.ir_version = min(model.ir_version, 10)
        onnx.checker.check_model(model, full_check=True)
        path = OUT / f"task{task}_upsample_v{opset}.onnx"
        onnx.save(model, path)
        print(path)
