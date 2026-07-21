#!/usr/bin/env python3
"""Generate task184's row/column group masks directly with OneHot."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v200_pool" / "task184.onnx"
OUTPUT = Path(__file__).with_name("task184_onehot_groups.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    nodes = []
    for node in graph.node:
        output = node.output[0] if node.output else ""
        if output in {"row_count_ci", "col_count_ci"}:
            next(attr for attr in node.attribute if attr.name == "to").i = onnx.TensorProto.INT8
        elif output in {"row_start", "col_start", "row_group", "col_group"}:
            node.input[2] = "q_zero_i8"
            node.input[7] = "group_y_zero" if output in {"row_group", "col_group"} else "q_zero_i8"
            if output in {"row_group", "col_group"}:
                node.input[5] = "q_zero_i8"
        if output in {"row_group", "col_group"}:
            # Prefix counts 0,1,2,3 become -1,0,1,2.  OneHot treats -1 as
            # out of range and emits zeros, while the three groups index 0..2.
            node.input[7] = "group_y_zero"
        elif output == "col_onehot_bool":
            nodes.append(helper.make_node(
                "OneHot", ["col_group", "group_depth", "group_values"],
                ["col_onehot"], axis=2,
            ))
            continue
        elif output == "row_onehot_bool":
            nodes.append(helper.make_node(
                "OneHot", ["row_group", "group_depth", "group_values"],
                ["row_onehot"], axis=3,
            ))
            continue
        elif output in {"col_onehot", "row_onehot"}:
            continue
        elif output == "counts_row_col":
            equation = next(attr for attr in node.attribute if attr.name == "equation")
            equation.s = b"nchw,ac,nahrt,nakuw->ncrk"
        nodes.append(node)
    del graph.node[:]
    graph.node.extend(nodes)

    removed = {"group_ids", "group_ids_col"}
    initializers = [init for init in graph.initializer if init.name not in removed]
    for init in initializers:
        if init.name in {"row_prefix_q", "col_prefix_q"}:
            values = numpy_helper.to_array(init).astype(np.int8)
            init.CopyFrom(numpy_helper.from_array(values, init.name))
    initializers.extend([
        numpy_helper.from_array(np.array(0, dtype=np.int8), "q_zero_i8"),
        numpy_helper.from_array(np.array(-1, dtype=np.int8), "group_y_zero"),
        numpy_helper.from_array(np.array(3, dtype=np.int64), "group_depth"),
        numpy_helper.from_array(np.array([0.0, 1.0], dtype=np.float32), "group_values"),
    ])
    del graph.initializer[:]
    graph.initializer.extend(initializers)

    changed = {
        "row_group", "col_group", "row_onehot_bool", "col_onehot_bool",
        "row_onehot", "col_onehot", "counts_row_col",
    }
    retained_info = [info for info in graph.value_info if info.name not in changed]
    del graph.value_info[:]
    graph.value_info.extend(retained_info)

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
