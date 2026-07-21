#!/usr/bin/env python3
"""Fuse exclusive Mul -> ReduceSum pairs into contraction Einsum nodes."""

import argparse
import string
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in values
    }
    types = {value.name: value.type.tensor_type.elem_type for value in values}
    initializers = {item.name: item for item in inferred.graph.initializer}
    for item in inferred.graph.initializer:
        shapes[item.name] = list(item.dims)
        types[item.name] = item.data_type

    nodes = list(model.graph.node)
    producer = {output: node for node in nodes for output in node.output if output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    supported = {
        onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT, onnx.TensorProto.DOUBLE,
        onnx.TensorProto.INT32, onnx.TensorProto.INT64,
    }
    replacements: dict[int, onnx.NodeProto] = {}
    keep_initializers: dict[tuple[int, int], str] = {}
    fused = 0

    for node in nodes:
        if node.op_type != "ReduceSum":
            continue
        mul = producer.get(node.input[0])
        if (mul is None or mul.op_type != "Mul" or
                len(consumers.get(mul.output[0], [])) != 1 or
                types.get(mul.output[0]) not in supported):
            continue
        product_shape = shapes[mul.output[0]]
        rank = len(product_shape)
        if len(node.input) > 1 and node.input[1]:
            axes = [int(x) for x in numpy_helper.to_array(initializers[node.input[1]]).reshape(-1)]
        else:
            axes_attr = next((a for a in node.attribute if a.name == "axes"), None)
            axes = list(axes_attr.ints) if axes_attr is not None else list(range(rank))
        axes = {axis % rank for axis in axes}
        keepdims = next((a.i for a in node.attribute if a.name == "keepdims"), 1)

        alphabet = iter(string.ascii_lowercase + string.ascii_uppercase)
        common = [next(alphabet) for _ in range(rank)]
        terms = []
        for name in mul.input:
            shape = shapes[name]
            offset = rank - len(shape)
            labels = []
            for index, dim in enumerate(shape):
                axis = offset + index
                if dim == product_shape[axis]:
                    labels.append(common[axis])
                elif dim == 1:
                    labels.append(next(alphabet))
                else:
                    raise ValueError(f"unsupported broadcast {shape} -> {product_shape}")
            terms.append("".join(labels))

        output_labels = []
        kept_reduced_labels = []
        for axis, dim in enumerate(product_shape):
            if axis not in axes:
                output_labels.append(common[axis])
            elif keepdims:
                if dim == 1:
                    output_labels.append(common[axis])
                else:
                    label = next(alphabet)
                    output_labels.append(label)
                    kept_reduced_labels.append(label)
        inputs = list(mul.input)
        if kept_reduced_labels:
            key = (types[mul.output[0]], len(kept_reduced_labels))
            name = keep_initializers.get(key)
            if name is None:
                name = f"einsum_keep_ones_{key[0]}_{key[1]}"
                dtype = onnx.helper.tensor_dtype_to_np_dtype(key[0])
                model.graph.initializer.append(
                    numpy_helper.from_array(np.ones([1] * key[1], dtype=dtype), name)
                )
                keep_initializers[key] = name
            inputs.append(name)
            terms.append("".join(kept_reduced_labels))
        equation = ",".join(terms) + "->" + "".join(output_labels)
        replacements[id(node)] = helper.make_node(
            "Einsum", inputs, list(node.output), name=node.name, equation=equation
        )
        fused += 1

    nodes = [replacements.get(id(node), node) for node in nodes]
    needed = {output.name for output in model.graph.output}
    live = []
    for node in reversed(nodes):
        if any(output in needed for output in node.output if output):
            live.append(node)
            needed.update(name for name in node.input if name)
    live.reverse()
    del model.graph.node[:]
    model.graph.node.extend(live)
    retained = [item for item in model.graph.initializer if item.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(retained)
    produced = {output for node in live for output in node.output if output}
    retained_vi = [value for value in model.graph.value_info if value.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, fused


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int)
    parser.add_argument("--source", type=Path)
    args = parser.parse_args()
    source = args.source or ROOT / "tmp_v58" / f"task{args.task:03d}.onnx"
    outdir = ROOT / f"solvers_task{args.task:03d}_mul_reducesum_einsum"
    outdir.mkdir(parents=True, exist_ok=True)
    model, count = rewrite(onnx.load(source))
    output = outdir / f"task{args.task:03d}.onnx"
    onnx.save(model, output)
    print(output, "fused", count)
