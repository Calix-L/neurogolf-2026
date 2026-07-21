#!/usr/bin/env python3
"""Drop task367's fifth masked propagation step from the v256 baseline."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v256_exact_rolling" / "task367.onnx"
OUTPUT = Path(__file__).resolve().parent / "task367_four_rounds_v256.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    fill = next(node for node in model.graph.node if node.output == ["v_fill"])
    if fill.input[0] != "r5c":
        raise RuntimeError(f"unexpected fill source: {fill.input[0]}")
    fill.input[0] = "r4c"

    needed = {value.name for value in model.graph.output}
    live = []
    for node in reversed(model.graph.node):
        if any(output in needed for output in node.output if output):
            live.append(node)
            needed.update(value for value in node.input if value)
    live.reverse()
    del model.graph.node[:]
    model.graph.node.extend(live)
    initializers = [item for item in model.graph.initializer if item.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
