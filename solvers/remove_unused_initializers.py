#!/usr/bin/env python3
"""Build exact candidates after deleting scorer-charged unused initializers."""

import argparse
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int, choices=[44, 382])
    args = parser.parse_args()
    task = args.task
    model = onnx.load(ROOT / "tmp_v56" / f"task{task:03d}.onnx")
    used = {name for node in model.graph.node for name in node.input}
    used.update(item.name for item in model.graph.output)
    retained = [item for item in model.graph.initializer if item.name in used]
    removed = [item.name for item in model.graph.initializer if item.name not in used]
    assert removed
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)
    onnx.checker.check_model(model, full_check=True)
    out_dir = ROOT / f"solvers_task{task:03d}_drop_unused"
    out_dir.mkdir(exist_ok=True)
    output = out_dir / f"task{task:03d}.onnx"
    onnx.save(model, output)
    print(output, removed)


if __name__ == "__main__":
    main()
