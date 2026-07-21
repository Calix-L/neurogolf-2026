#!/usr/bin/env python3
"""Compute only task319's three selected color bit-rows."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v201_pool" / "task319.onnx"
OUT = Path(__file__).resolve().parent / "task319_direct_selected_rows.onnx"


def selected_row(index: str, output: str, stem: str):
    return [
        helper.make_node(
            "Unsqueeze",
            [index, "direct_axis0"],
            [f"{stem}_index_vec"],
            name=f"{stem}_unsqueeze",
        ),
        helper.make_node(
            "OneHot",
            [f"{stem}_index_vec", "direct_depth10", "direct_onehot_values"],
            [f"{stem}_selector"],
            axis=-1,
            name=f"{stem}_onehot",
        ),
        helper.make_node(
            "Einsum",
            ["input", "safe_name_0", f"{stem}_selector"],
            [output],
            equation="bchw,w,pc->h",
            name=f"{stem}_direct_row",
        ),
    ]


def main() -> None:
    model = onnx.load(BASE)
    old = list(model.graph.node)

    # Node 0 generated all ten color rows; nodes 15:18 gathered only these three.
    nodes = list(old[1:15])
    nodes += selected_row("safe_name_33", "safe_name_43", "selected_c1")
    nodes += selected_row("safe_name_36", "safe_name_45", "selected_c2")
    nodes += selected_row("safe_name_39", "safe_name_47", "selected_c3")
    nodes += list(old[18:])

    initializers = list(model.graph.initializer)
    initializers += [
        numpy_helper.from_array(np.array(10, dtype=np.int64), name="direct_depth10"),
        numpy_helper.from_array(np.array([0], dtype=np.int64), name="direct_axis0"),
        numpy_helper.from_array(
            np.array([0.0, 1.0], dtype=np.float32), name="direct_onehot_values"
        ),
    ]
    stale = {"safe_name_24", "safe_name_43", "safe_name_45", "safe_name_47"}
    value_info = [vi for vi in model.graph.value_info if vi.name not in stale]
    graph = helper.make_graph(
        nodes,
        "task319_direct_selected_rows",
        list(model.graph.input),
        list(model.graph.output),
        initializer=initializers,
        value_info=value_info,
    )
    out = helper.make_model(graph, producer_name="codex-task319-direct-selected-rows")
    del out.opset_import[:]
    out.opset_import.extend(model.opset_import)
    out.ir_version = model.ir_version
    out = shape_inference.infer_shapes(out)
    onnx.checker.check_model(out, full_check=True)
    onnx.save(out, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
