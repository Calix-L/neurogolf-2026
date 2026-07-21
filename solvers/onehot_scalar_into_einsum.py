#!/usr/bin/env python3
"""Keep scalar OneHot's singleton axis and absorb it into a following Einsum."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from opt_common import fast_cost


def shapes_types(model: onnx.ModelProto):
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes, types = {}, {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        tensor = value.type.tensor_type
        dims = []
        if not tensor.HasField("shape"):
            continue
        for dim in tensor.shape.dim:
            if not dim.HasField("dim_value") or dim.dim_value <= 0:
                break
            dims.append(int(dim.dim_value))
        else:
            shapes[value.name], types[value.name] = dims, tensor.elem_type
    return shapes, types


def rewrite(model: onnx.ModelProto):
    shapes, types = shapes_types(model)
    nodes = list(model.graph.node)
    values = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    producers = {name: (index, node) for index, node in enumerate(nodes) for name in node.output}
    consumers = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    replacements, removed, additions, changed = {}, set(), [], 0
    for index, equal in enumerate(nodes):
        if equal.op_type != "Equal" or len(equal.input) != 2 or len(equal.output) != 1:
            continue
        cast_users = consumers.get(equal.output[0], [])
        if len(cast_users) != 1 or cast_users[0].op_type != "Cast":
            continue
        cast = cast_users[0]
        cast_index = nodes.index(cast)
        einsum_users = consumers.get(cast.output[0], [])
        if len(einsum_users) != 1 or einsum_users[0].op_type != "Einsum":
            continue
        einsum = einsum_users[0]
        palette_names = [name for name in equal.input if name in values]
        if len(palette_names) != 1:
            continue
        palette_name = palette_names[0]
        palette = values[palette_name].reshape(-1)
        if palette.size < 2 or not np.array_equal(palette, np.arange(palette.size, dtype=palette.dtype)):
            continue
        code = equal.input[1] if equal.input[0] == palette_name else equal.input[0]
        if shapes.get(code) != [1] or shapes.get(cast.output[0]) != [int(palette.size)]:
            continue
        output_type = types.get(cast.output[0])
        if output_type not in {TensorProto.FLOAT16, TensorProto.FLOAT}:
            continue

        indices = code
        code_producer = producers.get(code)
        if code_producer and code_producer[1].op_type == "Cast" and len(consumers.get(code, [])) == 1:
            source = code_producer[1].input[0]
            if types.get(source) in {TensorProto.INT32, TensorProto.INT64}:
                indices = source
                removed.add(code_producer[0])
        if types.get(indices) not in {TensorProto.INT32, TensorProto.INT64}:
            cast_indices = f"scalar_onehot_{changed}_indices"
            prefix = [helper.make_node("Cast", [indices], [cast_indices], to=TensorProto.INT32)]
            indices = cast_indices
        else:
            prefix = []

        equation_attr = next((attr for attr in einsum.attribute if attr.name == "equation"), None)
        if equation_attr is None:
            continue
        equation = equation_attr.s.decode()
        left, right = equation.split("->")
        terms = left.split(",")
        slot = list(einsum.input).index(cast.output[0])
        if "z" in equation:
            continue
        terms[slot] = "z" + terms[slot]
        equation_attr.s = (",".join(terms) + "->" + right).encode()

        depth_name = f"scalar_onehot_{changed}_depth"
        values_name = f"scalar_onehot_{changed}_values"
        additions.extend([
            numpy_helper.from_array(np.asarray(palette.size, np.int32), depth_name),
            numpy_helper.from_array(
                np.asarray([0, 1], dtype=helper.tensor_dtype_to_np_dtype(output_type)), values_name
            ),
        ])
        replacements[index] = prefix + [
            helper.make_node("OneHot", [indices, depth_name, values_name],
                             [cast.output[0]], axis=1)
        ]
        removed.update({index, cast_index})
        changed += 1

    if not changed:
        return model, 0
    rebuilt = []
    for index, node in enumerate(nodes):
        rebuilt.extend(replacements.get(index, []))
        if index not in removed:
            rebuilt.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend(additions)
    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    dead = {nodes[index].output[0] for index in removed if nodes[index].output}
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
