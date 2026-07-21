#!/usr/bin/env python3
"""Exact task173 rewrite: colors 1..10 and sentinel 0 remove grid Mod."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task173.onnx"
OUTPUT = Path(__file__).resolve().parent / "task173_shifted_colors.onnx"


def replace(model: onnx.ModelProto, name: str, value: np.ndarray) -> None:
    item = next(x for x in model.graph.initializer if x.name == name)
    item.CopyFrom(numpy_helper.from_array(value, name))


def main() -> None:
    model = onnx.load(SOURCE)
    init = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    if not np.array_equal(init["W"].reshape(-1), np.arange(-10, 0, dtype=np.float32)):
        raise RuntimeError("unexpected decoder")

    # Outside stays 0; an in-grid one-hot color c becomes c+1.
    replace(model, "W", np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1))
    replace(model, "sentinel_bias_173", np.array([0.0], np.float32))
    replace(model, "cls", np.arange(1, 11, dtype=np.uint8).reshape(1, 10, 1, 1))
    replace(model, "z10", np.zeros(11, dtype=np.uint8))
    replace(model, "u10", np.array(0, dtype=np.uint8))
    model.graph.initializer.extend([numpy_helper.from_array(np.array(1, np.uint8), "color_floor")])

    nodes = []
    removed = False
    for node in model.graph.node:
        if node.op_type == "Mod" and list(node.input) == ["gf", "u10"] and list(node.output) == ["gf_normal"]:
            removed = True
            continue
        for index, name in enumerate(node.input):
            if name == "gf_normal":
                node.input[index] = "gf"
        # These three guards mean "non-background color". Background moved 0->1.
        if list(node.output) in (["h_nz"], ["v_nz"], ["x_nz"]):
            if node.op_type != "Greater" or list(node.input)[1] != "u0":
                raise RuntimeError(f"unexpected nonzero guard {node.output}")
            node.input[1] = "color_floor"
        nodes.append(node)
    if not removed:
        raise RuntimeError("expected Mod not found")

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
