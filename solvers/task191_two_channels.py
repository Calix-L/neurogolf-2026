#!/usr/bin/env python3
"""Build isolated two-orientation task191 A/B candidates from the v282 graph."""

from copy import deepcopy
from itertools import combinations
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task191.onnx"
HERE = Path(__file__).resolve().parent


def build(keep: tuple[int, int]) -> onnx.ModelProto:
    model = onnx.load(SOURCE)
    graph = model.graph
    for output in ("validity_kernel", "paint_kernel"):
        node = next(n for n in graph.node if n.output and n.output[0] == output)
        inputs = list(node.input)
        node.input[:] = [inputs[i] for i in keep]
    shape = next(x for x in graph.initializer if x.name == "conv_bias_i32_q_shape")
    shape.CopyFrom(numpy_helper.from_array(np.array([2], np.int64), shape.name))
    del graph.value_info[:]
    needed = {x.name for x in graph.output}
    live = []
    for node in reversed(graph.node):
        if any(output in needed for output in node.output if output):
            live.append(deepcopy(node))
            needed.update(name for name in node.input if name)
    live.reverse()
    del graph.node[:]
    graph.node.extend(live)
    kept = [deepcopy(x) for x in graph.initializer if x.name in needed]
    del graph.initializer[:]
    graph.initializer.extend(kept)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    for keep in combinations(range(6), 2):
        path = HERE / f"task191_two_{keep[0]}{keep[1]}.onnx"
        onnx.save(build(keep), path)
        print(path)
