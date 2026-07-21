#!/usr/bin/env python3
"""Fold task138's nonzero-coordinate guard into its inner-range comparison."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v168_task148_concat_cast" / "task138.onnx"
TARGET = HERE / "task138_inner_range.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    replaced = {
        "row_lt_last", "col_lt_last", "row_inner_bool", "col_inner_bool"
    }
    old = [node for node in graph.node if any(name in replaced for name in node.output)]
    insert_at = min(list(graph.node).index(node) for node in old)
    for node in old:
        graph.node.remove(node)

    # At logical coordinate zero use 23, which is above every legal span in
    # this 23-coordinate baseline.  Other coordinates keep their own value.
    inner_range = np.arange(23, dtype=np.int32)
    inner_range[0] = 23
    graph.initializer.append(numpy_helper.from_array(inner_range, "inner_range"))
    graph.node.insert(
        insert_at,
        helper.make_node(
            "Less", ["inner_range", "row_span_minus_one"], ["row_inner_bool"],
            name="row_inner_direct",
        ),
    )
    graph.node.insert(
        insert_at + 1,
        helper.make_node(
            "Less", ["inner_range", "col_span_minus_one"], ["col_inner_bool"],
            name="col_inner_direct",
        ),
    )

    used = {name for node in graph.node for name in node.input if name}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
