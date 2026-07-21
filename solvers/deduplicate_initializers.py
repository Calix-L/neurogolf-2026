"""Merge byte-identical initializers within an ONNX graph."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx


def key(item: onnx.TensorProto) -> tuple:
    return (
        item.data_type,
        tuple(item.dims),
        item.raw_data,
        tuple(item.float_data),
        tuple(item.int32_data),
        tuple(item.int64_data),
        tuple(item.double_data),
        tuple(item.string_data),
    )


def rewrite(source: Path, output: Path) -> int:
    model = onnx.load(source)
    canonical: dict[tuple, str] = {}
    rename: dict[str, str] = {}
    kept = []
    for item in model.graph.initializer:
        signature = key(item)
        if signature in canonical:
            rename[item.name] = canonical[signature]
        else:
            canonical[signature] = item.name
            kept.append(item)
    if not rename:
        return 0
    for node in model.graph.node:
        node.input[:] = [rename.get(name, name) for name in node.input]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    # Duplicate initializer value_info entries are unnecessary after rewiring.
    retained_vi = [item for item in model.graph.value_info if item.name not in rename]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return len(rename)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    print(rewrite(args.source, args.output))
