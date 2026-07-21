#!/usr/bin/env python3
"""Fuse task213's gather/reduce grouping into compact Einsums."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v200_pool" / "task213.onnx"
OUT = Path(__file__).resolve().parent / "task213_fused_groups.onnx"


def direct_compact(weight: str, axis: str, stem: str):
    equation = f"bkhw,k,{axis}r->br"
    return [
        helper.make_node(
            "Einsum",
            ["input", weight, "group_map"],
            [f"{stem}_f32"],
            equation=equation,
            name=f"direct_{stem}",
        ),
        helper.make_node(
            "Cast",
            [f"{stem}_f32"],
            [stem],
            to=TensorProto.FLOAT16,
            name=f"cast_{stem}",
        ),
    ]


def main() -> None:
    model = onnx.load(BASE)
    graph = model.graph

    # hyp_idx groups every third row/column among the first 21 positions.
    group_map = np.zeros((30, 7), dtype=np.float32)
    for group in range(3):
        for compact in range(7):
            group_map[group + 3 * compact, compact] = 1.0

    remove_initializers = {"hyp_idx"}
    kept_initializers = [
        init for init in graph.initializer if init.name not in remove_initializers
    ]
    kept_initializers.append(numpy_helper.from_array(group_map, name="group_map"))

    # Keep full count paths because max(row/col count) selects orientation.
    keep_prefix_outputs = {"row_cnt", "col_cnt", "row_cnt_h", "col_cnt_h"}
    nodes = [
        node for node in graph.node[:8] if node.output[0] in keep_prefix_outputs
    ]
    nodes += direct_compact("weight_id", "h", "row_wid_compact")
    nodes += direct_compact("weight_cnt", "h", "row_cnt_compact")
    nodes += direct_compact("weight_id", "w", "col_wid_compact")
    nodes += direct_compact("weight_cnt", "w", "col_cnt_compact")
    nodes += list(graph.node[8:15])
    nodes += list(graph.node[23:])

    stale = {
        "row_wid", "col_wid", "row_wid_h", "col_wid_h",
        "row_wid_g3", "row_cnt_g3", "col_wid_g3", "col_cnt_g3",
        "row_wid_compact", "row_cnt_compact",
        "col_wid_compact", "col_cnt_compact",
    }
    value_info = [vi for vi in graph.value_info if vi.name not in stale]

    new_graph = helper.make_graph(
        nodes,
        "task213_fused_groups",
        list(graph.input),
        list(graph.output),
        initializer=kept_initializers,
        value_info=value_info,
    )
    new_model = helper.make_model(
        new_graph,
        producer_name="codex-task213-fused-groups",
    )
    del new_model.opset_import[:]
    new_model.opset_import.extend(model.opset_import)
    new_model.ir_version = model.ir_version
    new_model = shape_inference.infer_shapes(new_model)
    onnx.checker.check_model(new_model, full_check=True)
    onnx.save(new_model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
