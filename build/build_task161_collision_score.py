#!/usr/bin/env python3
"""Build a compact task161 solver with row/column collision tie-breaking."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "solvers_agent_task161_argmin" / "task161_interior2_total4.onnx"
OUT_DIR = ROOT / "solvers_agent_task161_argmin"
OUT = OUT_DIR / "task161_interior2_total4_collision.onnx"
OUT_MOMENT = OUT_DIR / "task161_interior2_total4_collision_moment.onnx"


def node(op, inputs, outputs, **attrs):
    return helper.make_node(op, inputs, outputs, **attrs)


def main():
    source = onnx.load(SOURCE)
    initializers = {x.name: x for x in source.graph.initializer}
    keep = [
        "e0", "W", "two", "ones_b", "ne0", "twoc", "fourc",
        "levels10c", "interior",
    ]
    nodes = [
        node("Einsum", ["input", "interior", "interior"], ["interior_count"],
             equation="ncrs,r,s->nc"),
        node("Einsum", ["input"], ["color_total"], equation="ncrs->nc"),
        node("Equal", ["interior_count", "twoc"], ["has_two_inside"]),
        node("Equal", ["color_total", "fourc"], ["has_four_cells"]),
        node("And", ["has_two_inside", "has_four_cells"], ["is_candidate"]),
        # Sum of squared per-row and per-column multiplicities.  The four laser
        # endpoints score 12 for one row + one column and 16 for two parallel
        # rows/columns, while accidental four-pixel candidates usually score 8.
        node("Einsum", ["input", "input"], ["row_collision"],
             equation="ncrs,ncrz->nc"),
        node("Einsum", ["input", "input"], ["col_collision"],
             equation="ncrs,nczs->nc"),
        node("Add", ["row_collision", "col_collision"], ["collision_score"]),
        node("Where", ["is_candidate", "collision_score", "ne0"], ["laser_score"]),
        node("ArgMax", ["laser_score"], ["best"], axis=1, keepdims=1),
        *source.graph.node[7:],
    ]
    graph = helper.make_graph(
        nodes,
        "task161_interior2_total4_collision",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [initializers[name] for name in keep],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = source.ir_version
    onnx.checker.check_model(model)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)

    # A separable high-coordinate moment resolves almost all remaining ties
    # without materializing row/column coordinate-sum tensors separately.  The
    # scale folds the collision coefficient into the initializer, avoiding a
    # 40-byte Mul output and keeping the scored cost below 600.
    f = np.expm1(0.5 * np.arange(30, dtype=np.float32))
    f /= f[24] * np.sqrt(np.float32(0.001))
    moment_init = numpy_helper.from_array(f, "moment_w")
    moment_nodes = list(nodes)
    moment_nodes[7:8] = [
        node("Einsum", ["input", "moment_w", "moment_w"], ["position_moment"],
             equation="ncrs,r,s->nc"),
        node("Sum", ["row_collision", "col_collision", "position_moment"],
             ["collision_score"]),
    ]
    moment_graph = helper.make_graph(
        moment_nodes,
        "task161_interior2_total4_collision_moment",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [initializers[name] for name in keep] + [moment_init],
    )
    moment_model = helper.make_model(moment_graph, opset_imports=[helper.make_opsetid("", 13)])
    moment_model.ir_version = source.ir_version
    onnx.checker.check_model(moment_model)
    onnx.save(moment_model, OUT_MOMENT)
    print(OUT_MOMENT)


if __name__ == "__main__":
    main()
