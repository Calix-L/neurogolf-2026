#!/usr/bin/env python3
"""Clip task361 transformation indices in INT16 before the required INT32 cast."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task361.onnx"
OUTPUT = Path(__file__).resolve().parent / "task361_clip_int16.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    graph.initializer.extend([
        numpy_helper.from_array(np.asarray(0, dtype=np.int16), "ci_min16"),
        numpy_helper.from_array(np.asarray(99, dtype=np.int16), "ci_max16"),
    ])
    rebuilt = []
    for node in graph.node:
        if "all_t32" in node.output:
            rebuilt.append(helper.make_node("Clip", ["all_t", "ci_min16", "ci_max16"],
                                            ["clipped_i16"], name="clip_indices_i16"))
            continue
        if "scatter_idx" in node.output:
            rebuilt.append(helper.make_node("Cast", ["clipped_i16"], ["scatter_idx"],
                                            to=TensorProto.INT32,
                                            name="scatter_indices_i32"))
            continue
        rebuilt.append(node)
    del graph.node[:]
    graph.node.extend(rebuilt)
    live = {name for node in graph.node for name in (*node.input, *node.output) if name}
    live.update(item.name for item in (*graph.input, *graph.output, *graph.initializer))
    for item in list(graph.value_info):
        if item.name not in live or item.name in {"scatter_idx"}:
            graph.value_info.remove(item)
    used = {name for node in graph.node for name in node.input}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
