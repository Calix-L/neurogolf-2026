#!/usr/bin/env python3
"""Remove single-use singleton Squeeze nodes feeding Einsum equations."""

from __future__ import annotations

import argparse
import string
from pathlib import Path

import onnx
from onnx import numpy_helper

from opt_common import fast_cost


def static_shapes(model: onnx.ModelProto):
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    result = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        dims = []
        tensor = value.type.tensor_type
        if not tensor.HasField("shape"):
            continue
        for dim in tensor.shape.dim:
            if not dim.HasField("dim_value") or dim.dim_value <= 0:
                break
            dims.append(int(dim.dim_value))
        else:
            result[value.name] = dims
    return result


def rewrite(model: onnx.ModelProto):
    shapes = static_shapes(model)
    values = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    nodes = list(model.graph.node)
    consumers = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    removed, changed = set(), 0
    for index, node in enumerate(nodes):
        if node.op_type != "Squeeze" or len(node.input) < 1 or len(node.output) != 1:
            continue
        users = consumers.get(node.output[0], [])
        if len(users) != 1 or users[0].op_type != "Einsum":
            continue
        einsum = users[0]
        source_shape, output_shape = shapes.get(node.input[0]), shapes.get(node.output[0])
        if source_shape is None or output_shape is None:
            continue
        axes = None
        if len(node.input) > 1 and node.input[1] in values:
            axes = [int(x) for x in values[node.input[1]].reshape(-1)]
        else:
            attr = next((item for item in node.attribute if item.name == "axes"), None)
            if attr is not None:
                axes = [int(x) for x in attr.ints]
        if axes is None:
            axes = [i for i, size in enumerate(source_shape) if size == 1]
        axes = sorted({axis + len(source_shape) if axis < 0 else axis for axis in axes})
        if any(axis < 0 or axis >= len(source_shape) or source_shape[axis] != 1 for axis in axes):
            continue
        if len(source_shape) - len(axes) != len(output_shape):
            continue
        attr = next((item for item in einsum.attribute if item.name == "equation"), None)
        if attr is None:
            continue
        equation = attr.s.decode()
        left, right = equation.split("->")
        terms = left.split(",")
        slot = list(einsum.input).index(node.output[0])
        term = terms[slot]
        if len(term) != len(output_shape) or any(ch not in string.ascii_letters for ch in term):
            continue
        available = [ch for ch in string.ascii_letters if ch not in equation]
        if len(available) < len(axes):
            continue
        chars, old = [], 0
        for axis in range(len(source_shape)):
            if axis in axes:
                chars.append(available.pop())
            else:
                chars.append(term[old])
                old += 1
        terms[slot] = "".join(chars)
        attr.s = (",".join(terms) + "->" + right).encode()
        einsum.input[slot] = node.input[0]
        removed.add(index)
        changed += 1
    if not changed:
        return model, 0
    rebuilt = [node for index, node in enumerate(nodes) if index not in removed]
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    dead = {nodes[index].output[0] for index in removed}
    kept_vi = [item for item in model.graph.value_info if item.name not in dead]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, changed


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for source in sorted(args.source.glob("task*.onnx")):
        raw = source.read_bytes()
        try:
            model, changed = rewrite(onnx.load_model_from_string(raw))
        except Exception as error:
            print("FAIL", source.name, type(error).__name__, error)
            continue
        if not changed:
            continue
        updated = model.SerializeToString()
        before, after = fast_cost(raw), fast_cost(updated)
        print(source.name, before, after, changed)
        if after < before:
            onnx.save(model, args.output / source.name)


if __name__ == "__main__":
    main()
