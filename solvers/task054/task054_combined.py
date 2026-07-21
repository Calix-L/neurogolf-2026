#!/usr/bin/env python3
"""Merge task054 reference erasure into the horizontal row scatter."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task054_compact_marker_rows.onnx"
OUTPUT = HERE / "task054_compact_rows_combined_render.onnx"


def node(op: str, inputs: list[str], output: str, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    rebuilt: list[onnx.NodeProto] = []
    changed: set[str] = set()

    for old in graph.node:
        output = old.output[0] if old.output else ""
        if output == "safe_name_320":
            # Reference rows will be written together with horizontal rows.
            changed.add(output)
            continue
        if output in {"task054_reference_rows_background_base",
                      "task054_reference_rows_background"}:
            # Rebuilt after stencil painting, so reference-row updates preserve
            # any marker stencil that happens to share those rows.
            changed.add(output)
            continue
        if output == "safe_name_330":
            rebuilt.append(node("GatherND", ["safe_name_47", "safe_name_329"],
                                output))
            changed.add(output)
            continue
        if output == "safe_name_337":
            rebuilt.append(node("ScatterND", ["safe_name_47", "safe_name_329",
                                              "safe_name_336"], output))
            changed.add(output)
            continue
        if output == "safe_name_311":
            rebuilt.extend([
                node("GatherND", ["safe_name_337",
                                  "task054_reference_indices"],
                     "task054_reference_rows_background_base"),
                node("ScatterElements",
                     ["task054_reference_rows_background_base",
                      "task054_reference_col_indices_i32",
                      "task054_reference_background_updates"],
                     "task054_reference_rows_background", axis=1),
                node("Unsqueeze", ["task054_reference_indices",
                                   "task054_unsqueeze_axes01"],
                     "task054_reference_row_indices4d"),
                node("Concat", ["task054_reference_row_indices4d",
                                "task054_direct_scatter_indices"],
                     "task054_combined_row_indices", axis=2),
                node("Unsqueeze", ["task054_reference_rows_background",
                                   "task054_unsqueeze_axes01"],
                     "task054_reference_row_updates4d"),
                node("Concat", ["task054_reference_row_updates4d",
                                "direct_h_paint"],
                     "task054_combined_row_updates", axis=2),
                node("ScatterND", ["safe_name_337",
                                   "task054_combined_row_indices",
                                   "task054_combined_row_updates"], output),
            ])
            changed.add(output)
            continue
        rebuilt.append(deepcopy(old))

    assert changed == {"safe_name_320", "safe_name_330", "safe_name_337",
                       "safe_name_311",
                       "task054_reference_rows_background_base",
                       "task054_reference_rows_background"}
    del graph.node[:]
    graph.node.extend(rebuilt)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
