#!/usr/bin/env python3
"""Exact task173 rewrite: signed -1 sentinel removes full-grid modulo.

v165 represents real colors as 0..9 and the 26x26 crop sentinel as uint8 10,
then allocates another 26x26 tensor for `grid % 10` before TopK/pattern logic.
Using int8 -1 for the sentinel preserves colors, ranks below every real color,
and is already rejected by the graph's `> 0` neighbor guards.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task173.onnx"
OUTPUT = Path(__file__).resolve().parent / "task173_signed_sentinel.onnx"


def replace_initializer(model: onnx.ModelProto, name: str, value: np.ndarray) -> None:
    item = next(x for x in model.graph.initializer if x.name == name)
    item.CopyFrom(numpy_helper.from_array(value, name))


def main() -> None:
    model = onnx.load(SOURCE)
    init = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    if not np.array_equal(init["W"].reshape(-1), np.arange(-10, 0, dtype=np.float32)):
        raise RuntimeError("unexpected v165 color decoder")
    if not np.array_equal(init["sentinel_bias_173"], np.array([10.0], np.float32)):
        raise RuntimeError("unexpected v165 sentinel bias")

    # Outside: -1. A one-hot color c: -1 + (c + 1) = c.
    replace_initializer(model, "W", np.arange(1, 11, dtype=np.float32).reshape(1, 10, 1, 1))
    replace_initializer(model, "sentinel_bias_173", np.array([-1.0], np.float32))

    # All former uint8 data in this graph are colors/family codes in 0..9.
    # Keep the family and color paths homogeneous as int8.
    for name in ("cls", "z10", "u0", "u2", "u3", "u4"):
        replace_initializer(model, name, init[name].astype(np.int8))
    replace_initializer(model, "u10", np.array(-1, dtype=np.int8))

    nodes = []
    removed = False
    for node in model.graph.node:
        if node.op_type == "Mod" and list(node.input) == ["gf", "u10"] and list(node.output) == ["gf_normal"]:
            removed = True
            continue
        for i, name in enumerate(node.input):
            if name == "gf_normal":
                node.input[i] = "gf"
        if node.op_type == "Cast":
            attr = next((a for a in node.attribute if a.name == "to"), None)
            if attr is not None and attr.i == TensorProto.UINT8:
                attr.i = TensorProto.INT8
        nodes.append(node)
    if not removed:
        raise RuntimeError("expected Mod node not found")

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
