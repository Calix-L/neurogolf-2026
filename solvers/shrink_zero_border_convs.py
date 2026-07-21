#!/usr/bin/env python3
"""Shrink all-zero spatial borders from single-use 2-D convolution kernels."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


WEIGHT_INPUT = {"Conv": 1, "ConvInteger": 1, "QLinearConv": 3}


def ints_attribute(node: onnx.NodeProto, name: str, default: list[int]) -> list[int]:
    for attribute in node.attribute:
        if attribute.name == name:
            return list(attribute.ints)
    return list(default)


def set_ints_attribute(node: onnx.NodeProto, name: str, values: list[int]) -> None:
    kept = [attribute for attribute in node.attribute if attribute.name != name]
    del node.attribute[:]
    node.attribute.extend(kept)
    node.attribute.append(helper.make_attribute(name, values))


def auto_pad_is_explicit(node: onnx.NodeProto) -> bool:
    for attribute in node.attribute:
        if attribute.name == "auto_pad":
            return attribute.s in {b"", b"NOTSET"}
    return True


def remove_unused_initializers(model: onnx.ModelProto) -> None:
    used = {name for node in model.graph.node for name in node.input}
    used.update(value.name for value in model.graph.output)
    kept = [initializer for initializer in model.graph.initializer if initializer.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)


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
        if weight_index is None or len(node.input) <= weight_index or not auto_pad_is_explicit(node):
            continue
        weight_name = node.input[weight_index]
        if use_count.get(weight_name) != 1 or weight_name not in initializers:
            continue
        initializer = initializers[weight_name]
        try:
            weight = numpy_helper.to_array(initializer)
        except Exception:
            continue
        if weight.ndim != 4 or weight.shape[2] < 1 or weight.shape[3] < 1:
            continue
        support = np.any(weight != 0, axis=(0, 1))
        positions = np.argwhere(support)
        if not len(positions):
            continue
        top, left = positions.min(axis=0).tolist()
        bottom, right = positions.max(axis=0).tolist()
        old_height, old_width = weight.shape[2:]
        if top == 0 and left == 0 and bottom == old_height - 1 and right == old_width - 1:
            continue

        dilations = ints_attribute(node, "dilations", [1, 1])
        if len(dilations) != 2:
            continue
        pads = ints_attribute(node, "pads", [0, 0, 0, 0])
        if len(pads) != 4:
            continue
        tail_height = old_height - 1 - bottom
        tail_width = old_width - 1 - right
        new_pads = [
            pads[0] - top * dilations[0],
            pads[1] - left * dilations[1],
            pads[2] - tail_height * dilations[0],
            pads[3] - tail_width * dilations[1],
        ]
        cropped = np.ascontiguousarray(weight[:, :, top : bottom + 1, left : right + 1])
        new_name = f"{weight_name}__cropped_{ordinal}"
        model.graph.initializer.append(numpy_helper.from_array(cropped, new_name))
        node.input[weight_index] = new_name
        set_ints_attribute(node, "kernel_shape", [cropped.shape[2], cropped.shape[3]])
        set_ints_attribute(node, "pads", new_pads)
        rewrites += 1
        removed += int(weight.size - cropped.size)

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
        print(f"{source.stem}: rewrites={count} removed_params={removed} -> {destination}")
        emitted += 1
    print(f"emitted={emitted}")


if __name__ == "__main__":
    main()
