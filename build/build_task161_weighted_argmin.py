#!/usr/bin/env python3
"""Compact task161 selector with count-first, position-sum tie breaking."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "solvers_agent_task161_argmin"
OUT = OUT_DIR / "task161_weighted_argmin.onnx"


def main() -> None:
    model = onnx.load(ROOT / "tmp_v107" / "task161.onnx")
    tail = list(model.graph.node)[17:]
    nodes = [
        helper.make_node(
            "Einsum", ["input", "row_score_w"], ["row_score"],
            equation="ncrs,r->nc", name="row_count_score",
        ),
        helper.make_node(
            "Einsum", ["input", "col_score_w"], ["col_score"],
            equation="ncrs,s->nc", name="col_position_score",
        ),
        helper.make_node("Add", ["row_score", "col_score"], ["score"]),
        helper.make_node("Greater", ["score", "two"], ["present"]),
        helper.make_node(
            "Where", ["present", "score", "absent_cost"],
            ["present_scores"],
        ),
        helper.make_node(
            "ArgMin", ["present_scores"], ["best"], axis=1, keepdims=1,
        ),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes + tail)
    keep = {"e0", "W", "two", "ones_b", "ne0", "levels10c"}
    initializers = [x for x in model.graph.initializer if x.name in keep]
    # Every cell contributes 10,000 plus its flattened position.  Thus count
    # dominates the positional tie breaker for the <=30x30 contract.
    initializers.extend([
        numpy_helper.from_array(
            10000.0 + 30.0 * np.arange(30, dtype=np.float32), "row_score_w"
        ),
        numpy_helper.from_array(np.arange(30, dtype=np.float32), "col_score_w"),
        numpy_helper.from_array(np.array(1.0e9, dtype=np.float32), "absent_cost"),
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
