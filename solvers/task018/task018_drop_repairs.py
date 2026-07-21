#!/usr/bin/env python3
"""Probe removal of task018's two conditional 1-D projection repairs."""
from pathlib import Path
import sys
import onnx

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))
from opt_common import topological_sort  # noqa: E402

SOURCE = ROOT / "tmp_v259_exact_rolling" / "task018.onnx"
OUTPUT = Path(__file__).with_name("task018_drop_repairs.onnx")


def build():
    model = onnx.load(SOURCE)
    replacements = {
        "ana_safe_name_123": "ana_safe_name_123_compact",
        "ana_safe_name_467": "ana_safe_name_467_compact",
    }
    for node in model.graph.node:
        node.input[:] = [replacements.get(name, name) for name in node.input]
    needed = {item.name for item in model.graph.output}
    live = []
    for node in reversed(model.graph.node):
        if any(out in needed for out in node.output if out):
            live.append(node); needed.update(name for name in node.input if name)
    live.reverse(); del model.graph.node[:]; model.graph.node.extend(live)
    kept = [x for x in model.graph.initializer if x.name in needed]
    del model.graph.initializer[:]; model.graph.initializer.extend(kept)
    names = needed | {out for node in live for out in node.output if out}
    kept_vi = [x for x in model.graph.value_info if x.name in names]
    del model.graph.value_info[:]; model.graph.value_info.extend(kept_vi)
    model = topological_sort(model); onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    onnx.save(build(), OUTPUT); print(OUTPUT)
