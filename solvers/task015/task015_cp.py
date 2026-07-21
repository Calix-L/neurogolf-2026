#!/usr/bin/env python3
"""Compile a trained low-rank task015 kernel to one ORT-fast Einsum."""

import argparse
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import TensorProto, helper, numpy_helper


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("artifact", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    a = torch.load(args.artifact, map_location="cpu", weights_only=True)
    left = a["left"].numpy().astype(np.float32)
    right = a["right"].numpy().astype(np.float32)
    row = a["row"].numpy().astype(np.float32)
    col = a["col"].numpy().astype(np.float32)
    phase = np.zeros((9, 30), np.float32)
    for k in range(9):
        for x in range(9):
            phase[k, x] = np.sqrt(.2) * np.sin(np.pi * (k + 1) * (x + 1) / 10)
    adjacency = np.asarray([2 * np.cos(np.pi * (k + 1) / 10) for k in range(9)], np.float32)
    response = np.stack([np.ones(9, np.float32), adjacency])
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    node = helper.make_node(
        "Einsum",
        ["input", "phase", "phase", "right", "row", "response",
         "col", "response", "left", "phase", "phase"],
        ["output"], equation="nirc,ur,vc,ti,ts,su,tq,qv,to,uR,vC->noRC")
    graph = helper.make_graph([node], "task015_cp", [x], [y], [
        numpy_helper.from_array(phase, "phase"),
        numpy_helper.from_array(left, "left"),
        numpy_helper.from_array(right, "right"),
        numpy_helper.from_array(response, "response"),
        numpy_helper.from_array(row, "row"),
        numpy_helper.from_array(col, "col"),
    ])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)], ir_version=8)
    onnx.checker.check_model(model, full_check=True)
    args.output.parent.mkdir(exist_ok=True)
    onnx.save(model, args.output)
    print(args.output)


if __name__ == "__main__":
    main()
