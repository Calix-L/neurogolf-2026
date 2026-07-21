#!/usr/bin/env python3
"""Map task361's harmless dummy indices in INT16 before casting for Scatter."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task361.onnx"
OUTPUT = Path(__file__).resolve().parent / "task361_mod_int16.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    graph.initializer.append(
        numpy_helper.from_array(np.asarray(100, dtype=np.int16), "mi_hundred")
    )
    rebuilt = []
    for node in graph.node:
        if "all_t32" in node.output:
            rebuilt.append(helper.make_node("Mod", ["all_t", "mi_hundred"],
                                            ["safe_i16"], name="safe_indices_mod100"))
            continue
        if "scatter_idx" in node.output:
            rebuilt.append(helper.make_node("Cast", ["safe_i16"], ["scatter_idx"],
                                            to=TensorProto.INT32,
                                            name="scatter_indices_i32"))
            continue
        rebuilt.append(node)
    del graph.node[:]
    graph.node.extend(rebuilt)
    live = {name for node in graph.node for name in (*node.input, *node.output) if name}
    live.update(item.name for item in (*graph.input, *graph.output, *graph.initializer))
    for item in list(graph.value_info):
        if item.name not in live or item.name == "scatter_idx":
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
