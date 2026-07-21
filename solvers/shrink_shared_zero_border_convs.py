#!/usr/bin/env python3
"""Shrink zero spatial borders from kernels shared only by convolution nodes."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


WEIGHT_INPUT = {"Conv": 1, "ConvInteger": 1, "QLinearConv": 3}


def ints_attribute(node: onnx.NodeProto, name: str, default: list[int]) -> list[int]:
    return next((list(attribute.ints) for attribute in node.attribute if attribute.name == name), list(default))


def set_ints_attribute(node: onnx.NodeProto, name: str, values: list[int]) -> None:
    kept = [attribute for attribute in node.attribute if attribute.name != name]
    del node.attribute[:]
    node.attribute.extend(kept)
    node.attribute.append(helper.make_attribute(name, values))


def explicit_padding(node: onnx.NodeProto) -> bool:
    return all(
        attribute.s in {b"", b"NOTSET"}
        for attribute in node.attribute
        if attribute.name == "auto_pad"
    )


def centered_weight_zero_is_raw_zero(
    node: onnx.NodeProto, initializers: dict[str, onnx.TensorProto]
) -> bool:
    if node.op_type == "Conv":
        return True
    zero_index = 5 if node.op_type == "QLinearConv" else 3
    if len(node.input) <= zero_index or not node.input[zero_index]:
        return True
    initializer = initializers.get(node.input[zero_index])
    if initializer is None:
        return False
    zero = numpy_helper.to_array(initializer)
    return bool(np.all(zero == 0))


def rewrite(model: onnx.ModelProto) -> tuple[int, int]:
    initializers = {initializer.name: initializer for initializer in model.graph.initializer}
    uses: dict[str, list[tuple[onnx.NodeProto, int]]] = {}
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            uses.setdefault(name, []).append((node, index))

    rewrites = 0
    removed = 0
    graph_outputs = {value.name for value in model.graph.output}
    for name, initializer in list(initializers.items()):
        consumers = uses.get(name, [])
        if len(consumers) < 2 or name in graph_outputs:
            continue
        if any(
            node.op_type not in WEIGHT_INPUT
            or index != WEIGHT_INPUT[node.op_type]
            or not explicit_padding(node)
            or not centered_weight_zero_is_raw_zero(node, initializers)
            for node, index in consumers
        ):
            continue
        try:
            weight = numpy_helper.to_array(initializer)
        except Exception:
            continue
        if weight.ndim != 4:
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

        cropped = np.ascontiguousarray(weight[:, :, top : bottom + 1, left : right + 1])
        for node, _ in consumers:
            dilations = ints_attribute(node, "dilations", [1, 1])
            pads = ints_attribute(node, "pads", [0, 0, 0, 0])
            if len(dilations) != 2 or len(pads) != 4:
                break
            tail_height = old_height - 1 - bottom
            tail_width = old_width - 1 - right
            new_pads = [
                pads[0] - top * dilations[0],
                pads[1] - left * dilations[1],
                pads[2] - tail_height * dilations[0],
                pads[3] - tail_width * dilations[1],
            ]
            set_ints_attribute(node, "kernel_shape", [cropped.shape[2], cropped.shape[3]])
            set_ints_attribute(node, "pads", new_pads)
        else:
            initializer.CopyFrom(numpy_helper.from_array(cropped, name))
            rewrites += 1
            removed += int(weight.size - cropped.size)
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
        print(f"{source.stem}: shared_kernels={count} removed_params={removed} -> {destination}")
        emitted += 1
    print(f"emitted={emitted}")


if __name__ == "__main__":
    main()
