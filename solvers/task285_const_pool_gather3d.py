#!/usr/bin/env python3
"""Precompute task285's constant pool and make two gathers directly 3-D."""

from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task285.onnx"
OUTPUT = Path(__file__).resolve().parent / "task285_const_pool_gather3d.onnx"


def pooled_seed(seed: np.ndarray) -> np.ndarray:
    """Evaluate the exact constant MaxPool once with ORT."""
    node = onnx.helper.make_node("MaxPool", ["x"], ["y"],
                                 kernel_shape=[5, 5], pads=[2, 2, 2, 2])
    graph = onnx.helper.make_graph(
        [node], "constant_pool",
        [onnx.helper.make_tensor_value_info("x", onnx.TensorProto.UINT8, list(seed.shape))],
        [onnx.helper.make_tensor_value_info("y", onnx.TensorProto.UINT8, list(seed.shape))],
    )
    model = onnx.helper.make_model(graph,
                                   opset_imports=[onnx.helper.make_opsetid("", 18)])
    model.ir_version = 10
    return ort.InferenceSession(model.SerializeToString()).run(["y"], {"x": seed})[0]


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    arrays = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    p1 = pooled_seed(arrays["minit"])

    for index, item in enumerate(graph.initializer):
        if item.name == "minit":
            graph.initializer[index].CopyFrom(numpy_helper.from_array(p1, "p1_const"))
        elif item.name in {"J1d", "I1d"}:
            graph.initializer[index].CopyFrom(
                numpy_helper.from_array(arrays[item.name].reshape(45, 1), item.name)
            )

    aliases = {"p1": "p1_const", "K3": "K", "I3": "II"}
    skip = {"m0", "p1", "K3", "I3"}
    rebuilt = []
    for node in graph.node:
        if any(output in skip for output in node.output):
            continue
        node.input[:] = [aliases.get(name, name) for name in node.input]
        rebuilt.append(node)
    del graph.node[:]
    graph.node.extend(rebuilt)
    live = {name for node in graph.node for name in (*node.input, *node.output) if name}
    live.update(item.name for item in (*graph.input, *graph.output, *graph.initializer))
    for item in list(graph.value_info):
        if item.name not in live or item.name in {"K", "II"}:
            graph.value_info.remove(item)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
