#!/usr/bin/env python3
"""Compact task161 selector using total count plus interior count."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
OUT_DIR = ROOT / "solvers_agent_task161_argmin"
OUT = OUT_DIR / "task161_interior2_total4.onnx"


def main() -> None:
    model = onnx.load(ROOT / "tmp_v107" / "task161.onnx")
    tail = list(model.graph.node)[17:]
    nodes = [
        helper.make_node(
            "Einsum", ["input", "interior", "interior"], ["interior_count"],
            equation="ncrs,r,s->nc", name="interior_count",
        ),
        helper.make_node(
            "Einsum", ["input"], ["color_total"],
            equation="ncrs->nc", name="color_total",
        ),
        helper.make_node("Equal", ["interior_count", "twoc"], ["has_two_inside"]),
        helper.make_node("Equal", ["color_total", "fourc"], ["has_four_cells"]),
        helper.make_node("And", ["has_two_inside", "has_four_cells"], ["is_laser"]),
        helper.make_node("Cast", ["is_laser"], ["laser_score"], to=TensorProto.FLOAT),
        helper.make_node("ArgMax", ["laser_score"], ["best"], axis=1, keepdims=1),
    ]
    del model.graph.node[:]
    model.graph.node.extend(nodes + tail)
    keep = {"e0", "W", "two", "twoc", "fourc", "ones_b", "ne0", "levels10c"}
    initializers = [x for x in model.graph.initializer if x.name in keep]
    initializers.append(
        numpy_helper.from_array(
            np.r_[0.0, np.ones(29, dtype=np.float32)].astype(np.float32),
            "interior",
        )
    )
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
