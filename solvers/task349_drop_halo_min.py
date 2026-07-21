#!/usr/bin/env python3
"""Test whether task349's halo QLinearConv is already capped at green=3."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_drop_halo_min.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    kept = []
    for node in model.graph.node:
        if node.output and node.output[0] == "halo3":
            continue
        node.input[:] = ["halo_u8" if name == "halo3" else name for name in node.input]
        kept.append(node)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    used = {name for node in model.graph.node for name in node.input if name}
    initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
