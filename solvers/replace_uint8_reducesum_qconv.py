#!/usr/bin/env python3
"""Replace small full UINT8 reductions with exact UINT8 QLinearConv sums."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


def inferred_meta(model: onnx.ModelProto) -> tuple[dict[str, int], dict[str, list[int] | None]]:
    inferred = onnx.shape_inference.infer_shapes(model)
    types: dict[str, int] = {}
    shapes: dict[str, list[int] | None] = {}
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    for value in values:
        if not value.type.HasField("tensor_type"):
            continue
        tensor_type = value.type.tensor_type
        types[value.name] = tensor_type.elem_type
        dims: list[int] = []
        for dim in tensor_type.shape.dim:
            if not dim.HasField("dim_value") or dim.dim_value <= 0:
                shapes[value.name] = None
                break
            dims.append(dim.dim_value)
        else:
            shapes[value.name] = dims
    return types, shapes


def cast_target(node: onnx.NodeProto) -> int | None:
    return next((attribute.i for attribute in node.attribute if attribute.name == "to"), None)


def add_shared_quantizers(model: onnx.ModelProto) -> tuple[str, str]:
    names = {initializer.name for initializer in model.graph.initializer}
    scale_name = "__reducesum_qconv_scale_one"
    zero_name = "__reducesum_qconv_zero_u8"
    if scale_name not in names:
        model.graph.initializer.append(numpy_helper.from_array(np.array(1.0, dtype=np.float32), scale_name))
    if zero_name not in names:
        model.graph.initializer.append(numpy_helper.from_array(np.array(0, dtype=np.uint8), zero_name))
    return scale_name, zero_name


def remove_unused_initializers(model: onnx.ModelProto) -> None:
    used = {name for node in model.graph.node for name in node.input}
    kept = [initializer for initializer in model.graph.initializer if initializer.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)


def rewrite(model: onnx.ModelProto) -> int:
    types, shapes = inferred_meta(model)
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    matches: list[tuple[onnx.NodeProto, onnx.NodeProto, list[int]]] = []
    for cast in model.graph.node:
        if cast.op_type != "Cast" or not cast.input or not cast.output:
            continue
        source = cast.input[0]
        shape = shapes.get(source)
        if types.get(source) != TensorProto.UINT8 or shape is None or len(shape) != 4 or shape[0] != 1:
            continue
        if cast_target(cast) not in {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE}:
            continue
        users = consumers.get(cast.output[0], [])
        if len(users) != 1 or users[0].op_type != "ReduceSum":
            continue
        reduce_sum = users[0]
        if shapes.get(reduce_sum.output[0]) != [1, 1, 1, 1]:
            continue
        if np.prod(shape, dtype=np.int64) > 255:
            continue
        matches.append((cast, reduce_sum, shape))

    if not matches:
        return 0

    scale_name, zero_name = add_shared_quantizers(model)
    weight_names: dict[tuple[int, int, int], str] = {}
    nodes = list(model.graph.node)
    for ordinal, (cast, reduce_sum, shape) in enumerate(matches):
        channels, height, width = shape[1:]
        key = (channels, height, width)
        weight_name = weight_names.get(key)
        if weight_name is None:
            weight_name = f"__reducesum_qconv_ones_{channels}_{height}_{width}"
            weight = np.ones((1, channels, height, width), dtype=np.uint8)
            model.graph.initializer.append(numpy_helper.from_array(weight, weight_name))
            weight_names[key] = weight_name

        insert_at = nodes.index(cast)
        nodes.remove(cast)
        nodes.remove(reduce_sum)
        original_output = reduce_sum.output[0]
        quantized_output = f"{original_output}__qsum_u8"
        qconv = helper.make_node(
            "QLinearConv",
            [cast.input[0], scale_name, zero_name, weight_name, scale_name, zero_name, scale_name, zero_name],
            [quantized_output],
            name=f"{original_output}__uint8_sum",
        )
        cast.input[0] = quantized_output
        cast.output[0] = original_output
        cast.name = f"{cast.name or original_output}__after_qsum_{ordinal}"
        nodes[insert_at:insert_at] = [qconv, cast]

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    remove_unused_initializers(model)
    return len(matches)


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
