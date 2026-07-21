#!/usr/bin/env python3
"""Absorb direct-input Conv bias into one spatial weight on one-hot inputs."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def pads(node: onnx.NodeProto) -> list[int]:
    return next((list(attribute.ints) for attribute in node.attribute if attribute.name == "pads"), [0, 0, 0, 0])


def remove_unused_initializers(model: onnx.ModelProto) -> None:
    used = {name for node in model.graph.node for name in node.input}
    used.update(value.name for value in model.graph.output)
    kept = [initializer for initializer in model.graph.initializer if initializer.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)


def rewrite(model: onnx.ModelProto) -> tuple[int, int]:
    graph_input = model.graph.input[0].name
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    use_count: dict[str, int] = {}
    for node in model.graph.node:
        for name in node.input:
            use_count[name] = use_count.get(name, 0) + 1

    rewrites = 0
    removed = 0
    for node in model.graph.node:
        if node.op_type != "Conv" or len(node.input) < 3 or node.input[0] != graph_input:
            continue
        weight_initializer = initializers.get(node.input[1])
        bias_initializer = initializers.get(node.input[2])
        if weight_initializer is None or bias_initializer is None:
            continue
        if use_count.get(node.input[1]) != 1 or use_count.get(node.input[2]) != 1:
            continue
        weight = numpy_helper.to_array(weight_initializer)
        bias = numpy_helper.to_array(bias_initializer).reshape(-1)
        if weight.ndim != 4 or weight.shape[1] != 10 or bias.size not in {1, weight.shape[0]}:
            continue
        node_pads = pads(node)
        if len(node_pads) != 4 or node_pads[0] > 0 or node_pads[1] > 0:
            continue
        if bias.size == 1:
            bias = np.repeat(bias, weight.shape[0])
        updated = np.array(weight, copy=True)
        updated[:, :, 0, 0] += bias[:, None]
        weight_initializer.CopyFrom(numpy_helper.from_array(updated, weight_initializer.name))
        del node.input[2:]
        rewrites += 1
        removed += int(bias.size)
    if rewrites:
        remove_unused_initializers(model)
    return rewrites, removed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    emitted = 0
    for source in sorted(args.input.glob("task*.onnx")):
        model = onnx.load(str(source))
        count, removed = rewrite(model)
        if not count:
            continue
        onnx.checker.check_model(model)
        destination = args.output / source.name
        onnx.save(model, str(destination))
        print(f"{source.stem}: biases={count} removed_params={removed} -> {destination}")
        emitted += 1
    print(f"emitted={emitted}")


if __name__ == "__main__":
    main()
