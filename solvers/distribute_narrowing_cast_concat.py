#!/usr/bin/env python3
"""Distribute a single narrowing Cast across a preceding Concat.

``Cast(Concat(xs), T) == Concat(Cast(x, T) for x in xs)``.  When ``T`` is
narrower than the common source dtype this replaces the charged wide Concat
output with a narrow one.  Duplicate Concat inputs share one pre-Cast.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto, helper


DTYPE_BYTES = {
    TensorProto.BOOL: 1,
    TensorProto.INT8: 1,
    TensorProto.UINT8: 1,
    TensorProto.FLOAT16: 2,
    TensorProto.BFLOAT16: 2,
    TensorProto.INT16: 2,
    TensorProto.UINT16: 2,
    TensorProto.FLOAT: 4,
    TensorProto.INT32: 4,
    TensorProto.UINT32: 4,
    TensorProto.DOUBLE: 8,
    TensorProto.INT64: 8,
    TensorProto.UINT64: 8,
    TensorProto.COMPLEX64: 8,
    TensorProto.COMPLEX128: 16,
}


def tensor_types(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    result = {
        value.name: int(value.type.tensor_type.elem_type)
        for value in values
        if value.type.HasField("tensor_type")
    }
    result.update({initializer.name: int(initializer.data_type) for initializer in inferred.graph.initializer})
    return result


def cast_target(node: onnx.NodeProto) -> int | None:
    for attribute in node.attribute:
        if attribute.name == "to":
            return int(attribute.i)
    return None


def unique_name(occupied: set[str], stem: str) -> str:
    name = stem
    suffix = 0
    while name in occupied:
        suffix += 1
        name = f"{stem}_{suffix}"
    occupied.add(name)
    return name


def rewrite(model: onnx.ModelProto) -> int:
    types = tensor_types(model)
    nodes = list(model.graph.node)
    producers = {output: index for index, node in enumerate(nodes) for output in node.output if output}
    uses = Counter(name for node in nodes for name in node.input if name)
    graph_outputs = {value.name for value in model.graph.output}
    occupied = {
        name
        for node in nodes
        for name in (*node.input, *node.output)
        if name
    }
    occupied.update(initializer.name for initializer in model.graph.initializer)
    count = 0

    # Work from the end so node indices before the current Cast remain stable.
    for cast_index in range(len(nodes) - 1, -1, -1):
        cast = nodes[cast_index]
        if cast.op_type != "Cast" or len(cast.input) != 1 or len(cast.output) != 1:
            continue
        concat_index = producers.get(cast.input[0])
        if concat_index is None:
            continue
        concat = nodes[concat_index]
        if concat.op_type != "Concat" or len(concat.output) != 1 or not concat.input:
            continue
        old_mid = concat.output[0]
        if uses[old_mid] != 1 or old_mid in graph_outputs:
            continue
        target = cast_target(cast)
        source_types = [types.get(name) for name in concat.input]
        if (
            target not in DTYPE_BYTES
            or any(dtype not in DTYPE_BYTES for dtype in source_types)
            or len(set(source_types)) != 1
            or DTYPE_BYTES[target] >= DTYPE_BYTES[source_types[0]]
        ):
            continue

        branch_casts = []
        branch_outputs: dict[str, str] = {}
        new_inputs = []
        for branch in concat.input:
            if branch not in branch_outputs:
                output = unique_name(occupied, f"{branch}__concat_narrow")
                branch_outputs[branch] = output
                branch_casts.append(helper.make_node(
                    "Cast", [branch], [output], to=target,
                    name=unique_name(occupied, f"{branch}__concat_narrow_cast"),
                ))
            new_inputs.append(branch_outputs[branch])
        concat.input[:] = new_inputs
        concat.output[0] = cast.output[0]
        nodes[concat_index:concat_index] = branch_casts
        # The insertion is before both the old concat and post-Cast.  Remove
        # the shifted post-Cast by object identity.
        nodes = [node for node in nodes if node is not cast]
        count += 1

        kept = [value for value in model.graph.value_info if value.name != old_mid]
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept)

    if count:
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        onnx.checker.check_model(model, full_check=True)
        onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return count


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    changed = []
    failures = []
    for path in sorted(args.source.glob("task*.onnx")):
        try:
            model = onnx.load(path)
            total = 0
            while True:
                count = rewrite(model)
                if not count:
                    break
                total += count
            if not total:
                continue
            destination = args.output / path.name
            onnx.save(model, destination)
            changed.append((path.name, total, destination.stat().st_size))
        except Exception as error:
            failures.append((path.name, type(error).__name__, str(error)))
    print(f"changed={len(changed)} failures={len(failures)}")
    for name, count, size in changed:
        print(f"{name} rewrites={count} bytes={size}")
    for name, kind, message in failures:
        print(f"FAIL {name} {kind}: {message}")


if __name__ == "__main__":
    main()
