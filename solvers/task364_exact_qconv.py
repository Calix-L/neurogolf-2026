"""Exact task364 compression: uint8 local code and fused final color lookup."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v90" / "task364.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_exact_qconv.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    conv_i = next(i for i, node in enumerate(nodes) if node.op_type == "ConvInteger")
    old = nodes[conv_i]
    constants = [
        numpy_helper.from_array(np.array(1, np.float32), "qxscale"),
        numpy_helper.from_array(np.array(0, np.uint8), "qxzero"),
        numpy_helper.from_array(np.array(1, np.float32), "qwscale"),
        numpy_helper.from_array(np.array(0, np.uint8), "qwzero"),
        numpy_helper.from_array(np.array(1, np.float32), "qyscale"),
        numpy_helper.from_array(np.array(0, np.uint8), "qyzero"),
        numpy_helper.from_array(np.array(255, np.uint8), "outside"),
    ]
    model.graph.initializer.extend(constants)
    nodes[conv_i] = helper.make_node(
        "QLinearConv",
        ["Gu", "qxscale", "qxzero", "Wc", "qwscale", "qwzero", "qyscale", "qyzero"],
        ["idx"],
        pads=[1, 1, 1, 1],
    )

    # SE5 is 0/4/8/16.  In-grid background is zero; the Pad sentinel keeps the
    # dynamic original rectangle distinct from unused 30x30 canvas cells.
    add_i = next(i for i, node in enumerate(nodes) if node.output == ["v1"])
    nodes.pop(add_i)
    pad = next(node for node in nodes if node.op_type == "Pad")
    pad.input[0] = "SE5"
    pad.input[2] = "outside"
    keys = next(item for item in model.graph.initializer if item.name == "K")
    values = numpy_helper.to_array(keys).copy()
    values[[0, 1, 2, 6], 0, 0] = [0, 4, 16, 8]
    keys.CopyFrom(numpy_helper.from_array(values, "K"))

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(f"{fast_cost(SOURCE.read_bytes())} -> {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
