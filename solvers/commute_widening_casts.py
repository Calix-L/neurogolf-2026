#!/usr/bin/env python3
"""Move widening Casts behind exact value-reordering operators.

For a pure indexing/shape operator ``F`` the identity

    F(Cast(x, T)) == Cast(F(x), T)

holds elementwise.  Delaying a widening cast replaces one charged wide
intermediate with its narrower source dtype.  The rewrite is deliberately
limited to single-use Cast outputs and operators whose data semantics are only
selection, repetition, or permutation.
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import onnx
from onnx import TensorProto, helper


REORDER_OPS = {
    "DepthToSpace",
    "Expand",
    "Flatten",
    "Gather",
    "GatherElements",
    "GatherND",
    "Identity",
    "Pad",
    "Reshape",
    "Slice",
    "SpaceToDepth",
    "Squeeze",
    "Tile",
    "Transpose",
    "Unsqueeze",
}
SHAPE_ONLY_OPS = {"Shape", "Size"}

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
    if node.op_type != "Cast":
        return None
    for attribute in node.attribute:
        if attribute.name == "to":
            return int(attribute.i)
    return None


def unique_name(model: onnx.ModelProto, stem: str) -> str:
    occupied = {
        name
        for node in model.graph.node
        for name in (*node.input, *node.output)
        if name
    }
    occupied.update(value.name for value in model.graph.input)
    occupied.update(value.name for value in model.graph.output)
    occupied.update(initializer.name for initializer in model.graph.initializer)
    name = stem
    suffix = 0
    while name in occupied:
        suffix += 1
        name = f"{stem}_{suffix}"
    return name


def rewrite_one(model: onnx.ModelProto) -> tuple[bool, str]:
    types = tensor_types(model)
    nodes = list(model.graph.node)
    producers = {output: index for index, node in enumerate(nodes) for output in node.output if output}
    uses = Counter(name for node in nodes for name in node.input if name)
    graph_outputs = {value.name for value in model.graph.output}

    for consumer_index, consumer in enumerate(nodes):
        if consumer.op_type not in REORDER_OPS | SHAPE_ONLY_OPS:
            continue
        if len(consumer.input) < 1 or len(consumer.output) != 1:
            continue
        cast_index = producers.get(consumer.input[0])
        if cast_index is None:
            continue
        cast = nodes[cast_index]
        if cast.op_type != "Cast" or len(cast.input) != 1 or len(cast.output) != 1:
            continue
        cast_output = cast.output[0]
        if uses[cast_output] != 1 or cast_output in graph_outputs:
            continue
        source_type = types.get(cast.input[0])
        target_type = cast_target(cast)
        if source_type not in DTYPE_BYTES or target_type not in DTYPE_BYTES:
            continue

        # Numeric Pad with its default zero value is a pure rearrangement plus
        # an exactly representable zero fill.  BOOL Pad is not implemented by
        # the competition ORT CPU provider, and an explicit constant may not
        # round-trip through the narrow dtype, so those cases stay untouched.
        if consumer.op_type == "Pad" and (
            source_type == TensorProto.BOOL
            or (len(consumer.input) >= 3 and bool(consumer.input[2]))
        ):
            continue

        # Shape and Size ignore tensor values and dtype, so the Cast disappears.
        if consumer.op_type in SHAPE_ONLY_OPS:
            consumer.input[0] = cast.input[0]
            del nodes[cast_index]
            del model.graph.node[:]
            model.graph.node.extend(nodes)
            onnx.checker.check_model(model, full_check=True)
            return True, f"remove-before-{consumer.op_type}"

        if DTYPE_BYTES[target_type] <= DTYPE_BYTES[source_type]:
            continue

        original_output = consumer.output[0]
        narrow_output = unique_name(model, f"{original_output}__pre_widen")
        consumer.input[0] = cast.input[0]
        consumer.output[0] = narrow_output
        cast.input[0] = narrow_output
        cast.output[0] = original_output

        # Remove the old Cast position and place it immediately after F.
        nodes_without_cast = [node for index, node in enumerate(nodes) if index != cast_index]
        new_consumer_index = nodes_without_cast.index(consumer)
        nodes_without_cast.insert(new_consumer_index + 1, cast)
        del model.graph.node[:]
        model.graph.node.extend(nodes_without_cast)
        onnx.checker.check_model(model, full_check=True)
        return True, consumer.op_type
    return False, ""


def rewrite(model: onnx.ModelProto) -> list[str]:
    changes: list[str] = []
    while True:
        changed, kind = rewrite_one(model)
        if not changed:
            break
        changes.append(kind)
    if changes:
        onnx.checker.check_model(model, full_check=True)
        onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return changes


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
            changes = rewrite(model)
            if not changes:
                continue
            destination = args.output / path.name
            onnx.save(model, destination)
            changed.append((path.name, changes, destination.stat().st_size))
        except Exception as error:  # A failed speculative rewrite never becomes a candidate.
            failures.append((path.name, type(error).__name__, str(error)))
    print(f"changed={len(changed)} failures={len(failures)}")
    for name, changes, size in changed:
        print(f"{name} rewrites={','.join(changes)} bytes={size}")
    for name, kind, message in failures:
        print(f"FAIL {name} {kind}: {message}")


if __name__ == "__main__":
    main()
