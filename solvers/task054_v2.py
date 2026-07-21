#!/usr/bin/env python3
"""Replace task054's three tiny FP16 sums with exact UINT8 QLinearConv."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "solvers_agent_task054_exact_post_v227" / "task054_scalar_casts_scatter_shape.onnx"
OUT = Path(__file__).resolve().parent / "task054_u8_window_sums.onnx"


def qsum(source: str, kernel: str, output: str) -> onnx.NodeProto:
    return helper.make_node(
        "QLinearConv",
        [source, "direct_v_scale", "direct_v_zero",
         kernel, "direct_v_scale", "direct_v_zero",
         "direct_v_scale", "direct_v_zero"],
        [output], name=f"task054_exact_{kernel}_{output}_sum",
    )


def main() -> None:
    model = onnx.load(SRC)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.ones((1, 1, 3, 3), np.uint8), "task054_ones3"),
        numpy_helper.from_array(np.ones((1, 1, 4, 4), np.uint8), "task054_ones4"),
    ])

    removed_casts = {"safe_name_62", "safe_name_66", "safe_name_70"}
    sums = {
        "safe_name_63": ("safe_name_61", "task054_ones3"),
        "safe_name_67": ("safe_name_65", "task054_ones3"),
        "safe_name_71": ("safe_name_69", "task054_ones4"),
    }
    rebuilt = []
    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output in removed_casts:
            continue
        if output in sums:
            source, kernel = sums[output]
            rebuilt.append(qsum(source, kernel, output))
            continue
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
