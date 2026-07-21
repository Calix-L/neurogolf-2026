#!/usr/bin/env python3
"""Build lower-parameter two-stage diagonal factorizations for fixed screening."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


HERE = Path(__file__).resolve().parent
BASE = HERE / "task324_conv1_negative_crop.onnx"


def kernel1(radius):
    size = 2 * radius + 1
    array = np.zeros((2, 1, size, size), np.uint8)
    q = np.arange(size)
    array[0, 0, q, q] = 1
    array[1, 0, q, size - 1 - q] = 1
    return array


def kernel2(radius):
    size = 2 * radius + 1
    array = np.zeros((1, 2, size, size), np.uint8)
    q = np.arange(size)
    array[0, 0, q, q] = 1
    array[0, 1, q, size - 1 - q] = 1
    return array


for r1, r2, dilation in [(3, 3, 6), (3, 3, 7), (2, 4, 5),
                          (4, 2, 8), (4, 2, 9)]:
    model = onnx.load(BASE)
    w1 = next(x for x in model.graph.initializer if x.name == "diag_stage1")
    w2 = next(x for x in model.graph.initializer if x.name == "diag_stage2")
    w1.CopyFrom(numpy_helper.from_array(kernel1(r1), "diag_stage1"))
    w2.CopyFrom(numpy_helper.from_array(kernel2(r2), "diag_stage2"))
    first = next(x for x in model.graph.node if x.output[0] == "diag_pair")
    second = next(x for x in model.graph.node if x.output[0] == "line_score")
    for attr in first.attribute:
        if attr.name == "pads":
            attr.ints[:] = [r1, r1, r1, r1]
    for attr in second.attribute:
        if attr.name == "pads":
            attr.ints[:] = [dilation * r2] * 4
        elif attr.name == "dilations":
            attr.ints[:] = [dilation, dilation]
    del model.graph.value_info[:]
    target = HERE / f"task324_factor_r{r1}_r{r2}_d{dilation}.onnx"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    print(target)
