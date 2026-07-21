#!/usr/bin/env python3
"""Move exact UINT8->wide Casts after small ReduceSum operations.

The rewrite preserves the externally visible ReduceSum output dtype while
performing the reduction in UINT8.  It is only emitted for statically small
inputs (at most 255 elements); callers must still prove the source value range
and validate that the reduced sum cannot overflow UINT8.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
from onnx import TensorProto


WIDE_EXACT_UINT8_TYPES = {
    TensorProto.FLOAT,
    TensorProto.FLOAT16,
    TensorProto.DOUBLE,
    TensorProto.INT32,
    TensorProto.INT64,
}


def inferred_types_and_sizes(model: onnx.ModelProto) -> tuple[dict[str, int], dict[str, int | None]]:
    inferred = onnx.shape_inference.infer_shapes(model)
    types: dict[str, int] = {}
    sizes: dict[str, int | None] = {}
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    for value in values:
        if not value.type.HasField("tensor_type"):
            continue
        tensor_type = value.type.tensor_type
        types[value.name] = tensor_type.elem_type
        size = 1
        for dim in tensor_type.shape.dim:
            if not dim.HasField("dim_value") or dim.dim_value <= 0:
                size = None
                break
            size *= dim.dim_value
        sizes[value.name] = size
    return types, sizes


def cast_target(node: onnx.NodeProto) -> int | None:
    return next((attribute.i for attribute in node.attribute if attribute.name == "to"), None)


def rewrite(model: onnx.ModelProto) -> int:
    types, sizes = inferred_types_and_sizes(model)
    rewritten = 0

    while True:
        consumers: dict[str, list[onnx.NodeProto]] = {}
        for node in model.graph.node:
            for name in node.input:
                consumers.setdefault(name, []).append(node)

        match: tuple[onnx.NodeProto, onnx.NodeProto] | None = None
        for cast in model.graph.node:
            if cast.op_type != "Cast" or not cast.input or not cast.output:
                continue
            if types.get(cast.input[0]) != TensorProto.UINT8:
                continue
            if cast_target(cast) not in WIDE_EXACT_UINT8_TYPES:
                continue
            if sizes.get(cast.input[0]) is None or sizes[cast.input[0]] > 255:
                continue
            users = consumers.get(cast.output[0], [])
            if len(users) != 1 or users[0].op_type != "ReduceSum":
                continue
            match = cast, users[0]
            break

        if match is None:
            return rewritten

        cast, reduce_sum = match
        nodes = list(model.graph.node)
        cast_index = nodes.index(cast)
        nodes.remove(cast)
        nodes.remove(reduce_sum)

        original_reduce_output = reduce_sum.output[0]
        reduced_uint8 = f"{original_reduce_output}__reduced_uint8"
        reduce_sum.input[0] = cast.input[0]
        reduce_sum.output[0] = reduced_uint8
        reduce_sum.name = f"{reduce_sum.name or original_reduce_output}__before_cast"
        cast.input[0] = reduced_uint8
        cast.output[0] = original_reduce_output
        cast.name = f"{cast.name or original_reduce_output}__after_reduce"

        nodes[cast_index:cast_index] = [reduce_sum, cast]
        del model.graph.node[:]
        model.graph.node.extend(nodes)
        rewritten += 1


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    emitted = 0
    for source in sorted(args.input.glob("task*.onnx")):
        model = onnx.load(str(source))
        count = rewrite(model)
        if not count:
            continue
        onnx.checker.check_model(model)
        destination = args.output / source.name
        onnx.save(model, str(destination))
        print(f"{source.stem}: rewrites={count} -> {destination}")
        emitted += 1
    print(f"emitted={emitted}")


if __name__ == "__main__":
    main()
