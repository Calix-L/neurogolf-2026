#!/usr/bin/env python3
"""Add a broadcast center-plus-offset stencil to the exact vector rewrite."""

from pathlib import Path

import numpy as np
import onnx
import onnxoptimizer
from onnx import helper, numpy_helper

from build_vector_segments import main as build_vector_segments


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task054_vector_segments.onnx"
TARGET = HERE / "task054_vector_compact_stencil.onnx"


def main() -> None:
    build_vector_segments()
    model = onnx.load(SOURCE)
    graph = model.graph
    arrays = {item.name: numpy_helper.to_array(item) for item in graph.initializer}
    dr = arrays["safe_name_28"].reshape(8)
    dc = arrays["safe_name_29"].reshape(8)
    template = np.stack(
        [np.zeros(8, np.int64), np.zeros(8, np.int64), dr, dc], axis=1
    )[None, :, :]
    graph.initializer.append(
        numpy_helper.from_array(template, name="vcs_stencil_offsets")
    )

    replaced = []
    skip = {"safe_name_325", "safe_name_326", "safe_name_327",
            "safe_name_328", "safe_name_329"}
    for item in graph.node:
        if any(name in skip for name in item.output):
            if item.output[0] == "safe_name_329":
                replaced.extend([
                    helper.make_node(
                        "Concat",
                        ["safe_name_25", "safe_name_25", "safe_name_323", "safe_name_324"],
                        ["vcs_centers"],
                        axis=1,
                    ),
                    helper.make_node(
                        "Unsqueeze", ["vcs_centers", "safe_name_16"],
                        ["vcs_centers_u"],
                    ),
                    helper.make_node(
                        "Add", ["vcs_centers_u", "vcs_stencil_offsets"],
                        ["safe_name_329"],
                    ),
                ])
            continue
        replaced.append(item)
    del graph.node[:]
    graph.node.extend(replaced)
    del graph.value_info[:]
    used = {name for item in graph.node for name in item.input}
    initializers = [item for item in graph.initializer if item.name in used]
    del graph.initializer[:]
    graph.initializer.extend(initializers)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    passes = [
        "eliminate_nop_cast", "eliminate_nop_flatten",
        "eliminate_consecutive_idempotent_ops", "eliminate_nop_concat",
        "eliminate_nop_transpose", "fuse_consecutive_concats",
        "fuse_consecutive_squeezes", "fuse_consecutive_transposes",
        "eliminate_common_subexpression", "eliminate_deadend",
        "eliminate_identity", "eliminate_unused_initializer",
        "eliminate_duplicate_initializer",
    ]
    model = onnxoptimizer.optimize(model, passes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
