#!/usr/bin/env python3
"""Screen even/asymmetric single-seed boxes for task018 component recovery."""

from pathlib import Path
import sys

import onnx


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v320_safe191_render" / "task018.onnx"
sys.path.insert(0, str(ROOT / "solvers"))
from opt_common import topological_sort  # noqa: E402


def build(kernel: int, row_before: int, col_before: int):
    model = onnx.load(SOURCE)
    row_after = kernel - 1 - row_before
    col_after = kernel - 1 - col_before
    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output in {"seed1_rows", "seed2_rows"}:
            for attr in node.attribute:
                if attr.name == "kernel_shape": attr.ints[:] = [kernel, 1]
                elif attr.name == "pads": attr.ints[:] = [row_before, 0, row_after, 0]
        elif output in {"seed1_cols", "seed2_cols"}:
            for attr in node.attribute:
                if attr.name == "kernel_shape": attr.ints[:] = [1, kernel]
                elif attr.name == "pads": attr.ints[:] = [0, col_before, 0, col_after]

    replacement = {"safe_name_119": "safe_name_117", "safe_name_434": "safe_name_432"}
    for node in model.graph.node:
        node.input[:] = [replacement.get(x, x) for x in node.input]
    needed = {x.name for x in model.graph.output}
    live = []
    for node in reversed(model.graph.node):
        if any(x in needed for x in node.output if x):
            live.append(node)
            needed.update(x for x in node.input if x)
    live.reverse()
    del model.graph.node[:]
    model.graph.node.extend(live)
    kept = [x for x in model.graph.initializer if x.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    live_names = needed | {x for node in live for x in node.output if x}
    kept_vi = [x for x in model.graph.value_info if x.name in live_names]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = topological_sort(model)
    onnx.checker.check_model(model, full_check=True)
    return model


HERE.mkdir(parents=True, exist_ok=True)
for kernel in (8, 10):
    for rb in (kernel // 2 - 1, kernel // 2):
        for cb in (kernel // 2 - 1, kernel // 2):
            path = HERE / f"task018_seed_k{kernel}_r{rb}_c{cb}.onnx"
            onnx.save(build(kernel, rb, cb), path)
            print(path)
