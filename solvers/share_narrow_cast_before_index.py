#!/usr/bin/env python3
"""Share one narrowing Cast across sibling exact indexing operations.

For sibling value-selection/permutation nodes ``F_i`` with one common data
source and target dtype:

    Cast(F_i(x), T) == F_i(Cast(x, T))

Sharing the pre-Cast can be cheaper than casting every wide indexed result
independently, especially when several slices/gathers reuse one input.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import onnx
from onnx import TensorProto, helper


REORDER_OPS = {
    "DepthToSpace", "Expand", "Flatten", "Gather", "GatherElements",
    "GatherND", "Identity", "Reshape", "Slice", "SpaceToDepth",
    "Squeeze", "Tile", "Transpose", "Unsqueeze",
}

DTYPE_BYTES = {
    TensorProto.BOOL: 1, TensorProto.INT8: 1, TensorProto.UINT8: 1,
    TensorProto.FLOAT16: 2, TensorProto.BFLOAT16: 2,
    TensorProto.INT16: 2, TensorProto.UINT16: 2,
    TensorProto.FLOAT: 4, TensorProto.INT32: 4, TensorProto.UINT32: 4,
    TensorProto.DOUBLE: 8, TensorProto.INT64: 8, TensorProto.UINT64: 8,
    TensorProto.COMPLEX64: 8, TensorProto.COMPLEX128: 16,
}


def tensor_types(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    result = {
        value.name: int(value.type.tensor_type.elem_type)
        for value in values if value.type.HasField("tensor_type")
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
    producers = {output: node for node in nodes for output in node.output if output}
    uses = Counter(name for node in nodes for name in node.input if name)
    graph_outputs = {value.name for value in model.graph.output}
    groups: dict[tuple[str, int], list[tuple[onnx.NodeProto, onnx.NodeProto]]] = defaultdict(list)

    for cast in nodes:
        if cast.op_type != "Cast" or len(cast.input) != 1 or len(cast.output) != 1:
            continue
        index = producers.get(cast.input[0])
        if (
            index is None or index.op_type not in REORDER_OPS
            or not index.input or len(index.output) != 1
            or uses[index.output[0]] != 1 or index.output[0] in graph_outputs
        ):
            continue
        source = index.input[0]
        source_type = types.get(source)
        target = cast_target(cast)
        if (
            source_type not in DTYPE_BYTES or target not in DTYPE_BYTES
            or DTYPE_BYTES[target] >= DTYPE_BYTES[source_type]
        ):
            continue
        groups[(source, target)].append((index, cast))

    groups = {key: rows for key, rows in groups.items() if len(rows) >= 2}
    if not groups:
        return 0

    occupied = {
        name for node in nodes for name in (*node.input, *node.output) if name
    }
    occupied.update(initializer.name for initializer in model.graph.initializer)
    insert_before: dict[int, list[onnx.NodeProto]] = defaultdict(list)
    remove_ids: set[int] = set()
    stale_values: set[str] = set()

    for (source, target), rows in groups.items():
        first_index = min(nodes.index(index) for index, _ in rows)
        narrow_source = unique_name(occupied, f"{source}__shared_index_narrow")
        pre_cast = helper.make_node(
            "Cast", [source], [narrow_source], to=target,
            name=unique_name(occupied, f"{source}__shared_index_narrow_cast"),
        )
        insert_before[first_index].append(pre_cast)
        for index, cast in rows:
            stale_values.add(index.output[0])
            index.input[0] = narrow_source
            index.output[0] = cast.output[0]
            remove_ids.add(id(cast))

    rebuilt = []
    for position, node in enumerate(nodes):
        rebuilt.extend(insert_before.get(position, ()))
        if id(node) not in remove_ids:
            rebuilt.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    kept = [value for value in model.graph.value_info if value.name not in stale_values]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return len(groups)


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
            count = rewrite(model)
            if not count:
                continue
            destination = args.output / path.name
            onnx.save(model, destination)
            changed.append((path.name, count, destination.stat().st_size))
        except Exception as error:
            failures.append((path.name, type(error).__name__, str(error)))
    print(f"changed={len(changed)} failures={len(failures)}")
    for name, count, size in changed:
        print(f"{name} groups={count} bytes={size}")
    for name, kind, message in failures:
        print(f"FAIL {name} {kind}: {message}")


if __name__ == "__main__":
    main()
