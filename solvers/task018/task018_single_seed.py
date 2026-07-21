#!/usr/bin/env python3
"""Replace task018's seed-plus-growth component with one wider seed box."""

from pathlib import Path
import sys

import onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))
from opt_common import topological_sort  # noqa: E402

SOURCE = ROOT / "tmp_v267_exact_rolling" / "task018.onnx"


def build(kernel: int):
    model = onnx.load(SOURCE)
    pad = kernel // 2
    for node in model.graph.node:
        if node.op_type != "MaxPool":
            continue
        if node.output and node.output[0] in {"seed1_rows", "seed2_rows"}:
            for attr in node.attribute:
                if attr.name == "kernel_shape": attr.ints[:] = [kernel, 1]
                elif attr.name == "pads": attr.ints[:] = [pad, 0, pad, 0]
        elif node.output and node.output[0] in {"seed1_cols", "seed2_cols"}:
            for attr in node.attribute:
                if attr.name == "kernel_shape": attr.ints[:] = [1, kernel]
                elif attr.name == "pads": attr.ints[:] = [0, pad, 0, pad]

    replacements = {"safe_name_119": "safe_name_117", "safe_name_434": "safe_name_432"}
    for node in model.graph.node:
        node.input[:] = [replacements.get(name, name) for name in node.input]

    needed = {item.name for item in model.graph.output}
    live = []
    for node in reversed(model.graph.node):
        if any(out in needed for out in node.output if out):
            live.append(node)
            needed.update(name for name in node.input if name)
    live.reverse()
    del model.graph.node[:]
    model.graph.node.extend(live)
    kept = [item for item in model.graph.initializer if item.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    live_names = needed | {out for node in live for out in node.output if out}
    kept_vi = [item for item in model.graph.value_info if item.name in live_names]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = topological_sort(model)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    for kernel in (9, 11):
        output = Path(__file__).with_name(f"task018_single_seed{kernel}.onnx")
        onnx.save(build(kernel), output)
        print(output)
