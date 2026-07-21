#!/usr/bin/env python3
"""Derive task319 column bounds from its existing packed row bitmasks."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task319.onnx"
OUTPUT = Path(__file__).resolve().parent / "task319_bitmask_columns.onnx"


def column_bounds(prefix: str, row_codes: str, first: str, last: str):
    nodes = [
        helper.make_node("Slice", [row_codes, "bm_slice_start", "bm_slice_end", "bm_slice_axis"],
                         [f"{prefix}_rows19"]),
        helper.make_node("Cast", [f"{prefix}_rows19"], [f"{prefix}_rows_u32"], to=TensorProto.UINT32),
    ]
    parts = [f"{prefix}_r{i}" for i in range(19)]
    nodes.append(helper.make_node("Split", [f"{prefix}_rows_u32"], parts,
                                  axis=0, num_outputs=19))
    union = parts[0]
    for index, part in enumerate(parts[1:], 1):
        merged = f"{prefix}_or{index}"
        nodes.append(helper.make_node("BitwiseOr", [union, part], [merged]))
        union = merged
    nodes.extend([
        helper.make_node("BitwiseAnd", [union, "bm_low_masks"], [f"{prefix}_low_bits"]),
        helper.make_node("Equal", [f"{prefix}_low_bits", "bm_zero_u32"], [f"{prefix}_low_zero"]),
        helper.make_node("Cast", [f"{prefix}_low_zero"], [f"{prefix}_low_zero_f16"],
                         to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", [f"{prefix}_low_zero_f16"], [f"{prefix}_first_f16"],
                         keepdims=0),
        helper.make_node("Cast", [f"{prefix}_first_f16"], [first], to=TensorProto.INT64),
        helper.make_node("GreaterOrEqual", [union, "bm_last_thresholds"], [f"{prefix}_high_set"]),
        helper.make_node("Cast", [f"{prefix}_high_set"], [f"{prefix}_high_set_f16"],
                         to=TensorProto.FLOAT16),
        helper.make_node("ReduceSum", [f"{prefix}_high_set_f16"], [f"{prefix}_last_f16"],
                         keepdims=0),
        helper.make_node("Cast", [f"{prefix}_last_f16"], [last], to=TensorProto.INT64),
    ])
    return nodes


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    graph.initializer.extend([
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), "bm_slice_start"),
        numpy_helper.from_array(np.asarray([19], dtype=np.int64), "bm_slice_end"),
        numpy_helper.from_array(np.asarray([0], dtype=np.int64), "bm_slice_axis"),
        numpy_helper.from_array(np.asarray([0, 2, 3], dtype=np.int64), "bm_count_axes"),
        numpy_helper.from_array(np.asarray([(1 << k) - 1 for k in range(1, 19)],
                                           dtype=np.uint32), "bm_low_masks"),
        numpy_helper.from_array(np.asarray([1 << k for k in range(1, 19)],
                                           dtype=np.uint32), "bm_last_thresholds"),
        numpy_helper.from_array(np.asarray(0, dtype=np.uint32), "bm_zero_u32"),
    ])

    skip = {
        "safe_name_25", "safe_name_44", "safe_name_46", "safe_name_48",
        "safe_name_53", "safe_name_54", "safe_name_55", "safe_name_56",
        "safe_name_61", "safe_name_62", "safe_name_63", "safe_name_64",
        "safe_name_69", "safe_name_70", "safe_name_71", "safe_name_72",
    }
    rebuilt = []
    inserted = False
    for node in graph.node:
        if "safe_name_26" in node.output:
            rebuilt.append(helper.make_node("ReduceSum", ["input", "bm_count_axes"],
                                            ["safe_name_26"], keepdims=0,
                                            name="direct_color_counts"))
            continue
        if any(output in skip for output in node.output):
            continue
        rebuilt.append(node)
        if "safe_name_47" in node.output and not inserted:
            rebuilt.extend(column_bounds("bm_c1", "safe_name_43", "safe_name_55", "safe_name_56"))
            rebuilt.extend(column_bounds("bm_c2", "safe_name_45", "safe_name_63", "safe_name_64"))
            rebuilt.extend(column_bounds("bm_c3", "safe_name_47", "safe_name_71", "safe_name_72"))
            inserted = True
    del graph.node[:]
    graph.node.extend(rebuilt)
    live = {name for node in graph.node for name in (*node.input, *node.output) if name}
    live.update(item.name for item in (*graph.input, *graph.output, *graph.initializer))
    for item in list(graph.value_info):
        if item.name not in live:
            graph.value_info.remove(item)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
