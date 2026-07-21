#!/usr/bin/env python3
"""Build an exact compact task161 solver using the literal ARC rule.

The selected color is the least frequent color that is present in the grid.
The existing compact renderer then marks cells whose first-row or first-column
color equals that selected color.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v107" / "task161.onnx"
OUT_DIR = ROOT / "solvers_agent_task161_argmin"
OUT = OUT_DIR / "task161_argmin_present.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old_nodes = list(model.graph.node)
    # Retain the already-audited compact renderer (selC -> output).
    tail = old_nodes[17:]
    select = [
        helper.make_node(
            "Einsum", ["input"], ["color_total"],
            equation="ncrs->nc", name="count_colors",
        ),
        helper.make_node(
            "Greater", ["color_total", "zero"], ["present"],
            name="present_colors",
        ),
        helper.make_node(
            "Where", ["present", "color_total", "absent_cost"],
            ["present_counts"], name="mask_absent_colors",
        ),
        helper.make_node(
            "ArgMin", ["present_counts"], ["best"],
            axis=1, keepdims=1, name="least_frequent_present_color",
        ),
    ]
    del model.graph.node[:]
    model.graph.node.extend(select + tail)

    keep = {"e0", "W", "two", "ones_b", "ne0", "levels10c"}
    initializers = [x for x in model.graph.initializer if x.name in keep]
    initializers.extend([
        numpy_helper.from_array(np.array(0, dtype=np.float32), "zero"),
        # The grid contract is at most 30x30, so 901 exceeds every real count.
        numpy_helper.from_array(np.array(901, dtype=np.float32), "absent_cost"),
    ])
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUT_DIR.mkdir(exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
