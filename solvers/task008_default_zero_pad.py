#!/usr/bin/env python3
"""Drop task008's redundant explicit zero Pad scalar (opset default is zero)."""
from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v86/task008.onnx"
OUT = Path(__file__).resolve().parent / "task008.onnx"


def main():
    model = onnx.load(SRC)
    changed = 0
    for node in model.graph.node:
        if node.op_type == "Pad" and len(node.input) >= 3 and node.input[2] == "u0":
            node.input[2] = ""
            changed += 1
    assert changed == 3, changed
    kept = [init for init in model.graph.initializer if init.name != "u0"]
    assert len(kept) + 1 == len(model.graph.initializer)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
