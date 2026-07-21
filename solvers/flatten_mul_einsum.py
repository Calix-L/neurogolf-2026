#!/usr/bin/env python3
"""Flatten exclusive elementwise Mul trees into one broadcasting Einsum."""

import argparse
import string
from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {}
    value_types = {}
    for value in (list(inferred.graph.input) + list(inferred.graph.value_info) +
                  list(inferred.graph.output)):
        shapes[value.name] = [
            dim.dim_value if dim.HasField("dim_value") else dim.dim_param
            for dim in value.type.tensor_type.shape.dim
        ]
        value_types[value.name] = value.type.tensor_type.elem_type
    for tensor in inferred.graph.initializer:
        shapes[tensor.name] = list(tensor.dims)
        value_types[tensor.name] = tensor.data_type
    nodes = list(model.graph.node)
    producer = {output: node for node in nodes for output in node.output if output}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in nodes:
        for name in node.input:
            consumers.setdefault(name, []).append(node)

    removed = 0
    replacements: dict[int, onnx.NodeProto] = {}
    for node in nodes:
        supported_types = {
            onnx.TensorProto.FLOAT16, onnx.TensorProto.FLOAT,
            onnx.TensorProto.DOUBLE, onnx.TensorProto.INT32,
            onnx.TensorProto.INT64,
        }
        if (node.op_type != "Mul" or
                value_types.get(node.output[0]) not in supported_types):
            continue

        def leaves(name: str) -> list[str]:
            nonlocal removed
            parent = producer.get(name)
            if (parent is None or parent.op_type != "Mul" or
                    value_types.get(parent.output[0]) != value_types[node.output[0]] or
                    len(consumers.get(name, [])) != 1):
                return [name]
            removed += 1
            result: list[str] = []
            for item in parent.input:
                result.extend(leaves(item))
            return result

        before = removed
        inputs: list[str] = []
        for name in node.input:
            inputs.extend(leaves(name))
        if removed > before:
            output_shape = shapes[node.output[0]]
            alphabet = iter(string.ascii_lowercase + string.ascii_uppercase)
            output_labels = [next(alphabet) for _ in output_shape]
            terms = []
            for name in inputs:
                shape = shapes[name]
                offset = len(output_shape) - len(shape)
                labels = []
                for index, dim in enumerate(shape):
                    output_dim = output_shape[offset + index]
                    if dim == output_dim:
                        labels.append(output_labels[offset + index])
                    elif dim == 1:
                        labels.append(next(alphabet))
                    else:
                        raise ValueError(
                            f"unsupported broadcast {name}: {shape} -> {output_shape}"
                        )
                terms.append("".join(labels))
            equation = ",".join(terms) + "->" + "".join(output_labels)
            replacements[id(node)] = helper.make_node(
                "Einsum", inputs, list(node.output), name=node.name,
                equation=equation,
            )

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
    kept = [item for item in model.graph.initializer if item.name in needed]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    produced = {output for node in live for output in node.output if output}
    kept_vi = [item for item in model.graph.value_info if item.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, removed


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    source = ROOT / "tmp_v58" / f"task{args.task:03d}.onnx"
    outdir = ROOT / f"solvers_task{args.task:03d}_mul_einsum"
    outdir.mkdir(parents=True, exist_ok=True)
    model, count = rewrite(onnx.load(source))
    output = outdir / f"task{args.task:03d}.onnx"
    onnx.save(model, output)
    print(output, "removed", count)
