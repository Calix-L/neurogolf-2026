#!/usr/bin/env python3
"""Fixed-corpus probe: drop task018's two 5x5 component growth states."""
from pathlib import Path
import sys

import onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))
from opt_common import topological_sort  # noqa: E402

SOURCE = ROOT / "tmp_v259_exact_rolling" / "task018.onnx"
OUTPUT = Path(__file__).with_name("task018_drop_growth.onnx")


def build():
    model = onnx.load(SOURCE)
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
    OUTPUT.parent.mkdir(exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
