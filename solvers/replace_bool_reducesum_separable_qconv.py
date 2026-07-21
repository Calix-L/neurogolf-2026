#!/usr/bin/env python3
"""Use two small UINT8 QLinearConvs for bounded 2-D boolean sums."""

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
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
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


def set_cast_target(node: onnx.NodeProto, target: int) -> None:
    for attribute in node.attribute:
        if attribute.name == "to":
            attribute.i = target
            return
    node.attribute.append(helper.make_attribute("to", target))


def scalar_initializer(model: onnx.ModelProto, dtype: np.dtype, value: int | float, name: str) -> str:
    for initializer in model.graph.initializer:
        array = numpy_helper.to_array(initializer)
        if array.size == 1 and array.dtype == dtype and array.reshape(-1)[0] == value:
            return initializer.name
    model.graph.initializer.append(numpy_helper.from_array(np.array(value, dtype=dtype), name))
    return name


def ones_initializer(model: onnx.ModelProto, shape: tuple[int, ...], name: str) -> str:
    for initializer in model.graph.initializer:
        array = numpy_helper.to_array(initializer)
        if array.dtype == np.uint8 and tuple(array.shape) == shape and np.all(array == 1):
            return initializer.name
    model.graph.initializer.append(numpy_helper.from_array(np.ones(shape, dtype=np.uint8), name))
    return name


def remove_unused_initializers(model: onnx.ModelProto) -> None:
    used = {name for node in model.graph.node for name in node.input}
    used.update(value.name for value in model.graph.output)
    kept = [initializer for initializer in model.graph.initializer if initializer.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)


def rewrite(model: onnx.ModelProto) -> int:
    types, shapes = inferred_meta(model)
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    matches: list[tuple[onnx.NodeProto, onnx.NodeProto, list[int], int]] = []
    for cast in model.graph.node:
        if cast.op_type != "Cast" or not cast.input or not cast.output:
            continue
        shape = shapes.get(cast.input[0])
        target = cast_target(cast)
        if types.get(cast.input[0]) != TensorProto.BOOL or shape is None:
            continue
        if len(shape) != 4 or shape[0] != 1 or shape[1] != 1:
            continue
        if target not in {TensorProto.FLOAT, TensorProto.FLOAT16, TensorProto.DOUBLE}:
            continue
        height, width = shape[2], shape[3]
        if height * width > 255:
            continue
        users = consumers.get(cast.output[0], [])
        if len(users) != 1 or users[0].op_type != "ReduceSum":
            continue
        reduce_sum = users[0]
        if shapes.get(reduce_sum.output[0]) != [1, 1, 1, 1]:
            continue
        matches.append((cast, reduce_sum, shape, target))

    if not matches:
        return 0

    scale = scalar_initializer(model, np.dtype(np.float32), 1.0, "__bool_sum_scale_one")
    zero = scalar_initializer(model, np.dtype(np.uint8), 0, "__bool_sum_zero_u8")
    nodes = list(model.graph.node)
    for ordinal, (cast, reduce_sum, shape, wide_target) in enumerate(matches):
        height, width = shape[2], shape[3]
        row_weight = ones_initializer(
            model, (1, 1, 1, width), f"__bool_sum_row_ones_{width}"
        )
        col_weight = ones_initializer(
            model, (1, 1, height, 1), f"__bool_sum_col_ones_{height}"
        )
        set_cast_target(cast, TensorProto.UINT8)
        cast.name = f"{cast.name or cast.output[0]}__to_uint8"

        original_output = reduce_sum.output[0]
        row_sum = f"{original_output}__row_sum_u8"
        total_sum = f"{original_output}__total_sum_u8"
        row_conv = helper.make_node(
            "QLinearConv",
            [cast.output[0], scale, zero, row_weight, scale, zero, scale, zero],
            [row_sum],
            name=f"{original_output}__row_sum",
        )
        col_conv = helper.make_node(
            "QLinearConv",
            [row_sum, scale, zero, col_weight, scale, zero, scale, zero],
            [total_sum],
            name=f"{original_output}__col_sum",
        )
        wide_cast = helper.make_node(
            "Cast",
            [total_sum],
            [original_output],
            name=f"{original_output}__wide_after_sum_{ordinal}",
            to=wide_target,
        )
        reduce_index = nodes.index(reduce_sum)
        nodes.remove(reduce_sum)
        nodes[reduce_index:reduce_index] = [row_conv, col_conv, wide_cast]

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
