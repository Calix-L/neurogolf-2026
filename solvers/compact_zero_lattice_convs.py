#!/usr/bin/env python3
"""Compact convolution kernels whose nonzeros lie on a coarser lattice."""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


WEIGHT_INPUT = {"Conv": 1, "ConvTranspose": 1, "ConvInteger": 1, "QLinearConv": 3}


def ints_attribute(node: onnx.NodeProto, name: str, default: list[int]) -> list[int]:
    return next((list(attribute.ints) for attribute in node.attribute if attribute.name == name), list(default))


def set_ints_attribute(node: onnx.NodeProto, name: str, values: list[int]) -> None:
    kept = [attribute for attribute in node.attribute if attribute.name != name]
    del node.attribute[:]
    node.attribute.extend(kept)
    node.attribute.append(helper.make_attribute(name, values))


def centered_weight_zero_is_raw_zero(
    node: onnx.NodeProto, initializers: dict[str, onnx.TensorProto]
) -> bool:
    if node.op_type in {"Conv", "ConvTranspose"}:
        return True
    zero_index = 5 if node.op_type == "QLinearConv" else 3
    if len(node.input) <= zero_index or not node.input[zero_index]:
        return True
    initializer = initializers.get(node.input[zero_index])
    return initializer is not None and bool(np.all(numpy_helper.to_array(initializer) == 0))


def remove_unused_initializers(model: onnx.ModelProto) -> None:
    used = {name for node in model.graph.node for name in node.input}
    used.update(value.name for value in model.graph.output)
    kept = [initializer for initializer in model.graph.initializer if initializer.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)


def coordinate_gcd(coordinates: np.ndarray) -> int:
    positive = [int(value) for value in coordinates if value > 0]
    return math.gcd(*positive) if positive else 1


def rewrite(model: onnx.ModelProto) -> tuple[int, int]:
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    use_count: dict[str, int] = {}
    for node in model.graph.node:
        for name in node.input:
            use_count[name] = use_count.get(name, 0) + 1

    rewrites = 0
    removed = 0
    for ordinal, node in enumerate(model.graph.node):
        weight_index = WEIGHT_INPUT.get(node.op_type)
        if weight_index is None or len(node.input) <= weight_index:
            continue
        weight_name = node.input[weight_index]
        if use_count.get(weight_name) != 1 or weight_name not in initializers:
            continue
        if not centered_weight_zero_is_raw_zero(node, initializers):
            continue
        if any(
            attribute.name == "auto_pad" and attribute.s not in {b"", b"NOTSET"}
            for attribute in node.attribute
        ):
            continue
        weight = numpy_helper.to_array(initializers[weight_name])
        if weight.ndim != 4:
            continue
        support = np.any(weight != 0, axis=(0, 1))
        positions = np.argwhere(support)
        if not len(positions):
            continue
        rows = np.unique(positions[:, 0])
        columns = np.unique(positions[:, 1])
        row_step = coordinate_gcd(rows)
        column_step = coordinate_gcd(columns)
        if row_step == 1 and column_step == 1:
            continue
        if (weight.shape[2] - 1) % row_step or (weight.shape[3] - 1) % column_step:
            continue

        compact = np.ascontiguousarray(weight[:, :, ::row_step, ::column_step])
        # The gcd construction guarantees every skipped lattice position is zero.
        expanded_support = np.zeros_like(support)
        expanded_support[::row_step, ::column_step] = np.any(compact != 0, axis=(0, 1))
        if not np.array_equal(expanded_support, support):
            continue
        dilations = ints_attribute(node, "dilations", [1, 1])
        if len(dilations) != 2:
            continue
        new_name = f"{weight_name}__lattice_{ordinal}"
        model.graph.initializer.append(numpy_helper.from_array(compact, new_name))
        node.input[weight_index] = new_name
        set_ints_attribute(node, "kernel_shape", [compact.shape[2], compact.shape[3]])
        set_ints_attribute(
            node,
            "dilations",
            [dilations[0] * row_step, dilations[1] * column_step],
        )
        rewrites += 1
        removed += int(weight.size - compact.size)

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
        print(f"{source.stem}: lattice_kernels={count} removed_params={removed} -> {destination}")
        emitted += 1
    print(f"emitted={emitted}")


if __name__ == "__main__":
    main()
