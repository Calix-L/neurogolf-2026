#!/usr/bin/env python3
"""Move identical single-use branch Casts behind Concat.

For inputs of one common source dtype, this exact identity holds::

    Concat(Cast(x, T), Cast(y, T), ...) == Cast(Concat(x, y, ...), T)

The rewrite removes one charged Cast output per branch and introduces only one
post-Concat Cast output.  It is restricted to single-use branch Casts and to
statically inferred, identical source element types.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto, helper


def tensor_types(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    result = {
        value.name: value.type.tensor_type.elem_type
        for value in values
        if value.type.HasField("tensor_type")
    }
    result.update({initializer.name: initializer.data_type for initializer in inferred.graph.initializer})
    return result


def cast_target(node: onnx.NodeProto) -> int | None:
    if node.op_type != "Cast":
        return None
    for attribute in node.attribute:
        if attribute.name == "to":
            return int(attribute.i)
    return None


def rewrite(model: onnx.ModelProto) -> int:
    types = tensor_types(model)
    producers = {output: node for node in model.graph.node for output in node.output if output}
    uses = Counter(name for node in model.graph.node for name in node.input if name)
    removable: set[int] = set()
    replacements: dict[int, tuple[list[str], str, int]] = {}
    occupied = set(producers) | {value.name for value in model.graph.input} | {
        value.name for value in model.graph.output
    }

    for index, node in enumerate(model.graph.node):
        if node.op_type != "Concat" or len(node.input) < 2 or len(node.output) != 1:
            continue
        casts = [producers.get(name) for name in node.input]
        if any(cast is None or cast.op_type != "Cast" or len(cast.input) != 1 or len(cast.output) != 1
               for cast in casts):
            continue
        targets = [cast_target(cast) for cast in casts]
        if any(target is None for target in targets) or len(set(targets)) != 1:
            continue
        if any(uses[cast.output[0]] != 1 for cast in casts):
            continue
        source_names = [cast.input[0] for cast in casts]
        source_types = [types.get(name) for name in source_names]
        if any(dtype is None for dtype in source_types) or len(set(source_types)) != 1:
            continue
        if source_types[0] == targets[0]:
            continue
        temp = f"{node.output[0]}__pre_shared_cast"
        suffix = 0
        while temp in occupied:
            suffix += 1
            temp = f"{node.output[0]}__pre_shared_cast_{suffix}"
        occupied.add(temp)
        replacements[index] = (source_names, temp, int(targets[0]))
        removable.update(id(cast) for cast in casts)

    if not replacements:
        return 0

    new_nodes = []
    for index, node in enumerate(model.graph.node):
        if id(node) in removable:
            continue
        if index not in replacements:
            new_nodes.append(node)
            continue
        source_names, temp, target = replacements[index]
        original_output = node.output[0]
        node.input[:] = source_names
        node.output[0] = temp
        new_nodes.append(node)
        new_nodes.append(helper.make_node(
            "Cast", [temp], [original_output], to=target,
            name=f"{original_output}__shared_cast",
        ))
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return len(replacements)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    changed = []
    for path in sorted(args.source.glob("task*.onnx")):
        model = onnx.load(path)
        count = rewrite(model)
        if not count:
            continue
        destination = args.output / path.name
        onnx.save(model, destination)
        changed.append((path.name, count, destination.stat().st_size))
    print(f"changed={len(changed)}")
    for name, count, size in changed:
        print(f"{name} rewrites={count} bytes={size}")


if __name__ == "__main__":
    main()
