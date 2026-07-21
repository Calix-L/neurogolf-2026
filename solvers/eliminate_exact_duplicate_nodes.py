#!/usr/bin/env python3
"""Eliminate exact duplicate deterministic ONNX nodes across a model set."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx

from opt_common import fast_cost, topological_sort


NONDETERMINISTIC = {
    "Bernoulli", "Dropout", "Multinomial", "RandomNormal",
    "RandomNormalLike", "RandomUniform", "RandomUniformLike",
}

COMMUTATIVE = {"Add", "And", "Equal", "Max", "Min", "Mul", "Or", "Xor"}
FLOAT_TYPES = {
    onnx.TensorProto.FLOAT, onnx.TensorProto.FLOAT16,
    onnx.TensorProto.DOUBLE, onnx.TensorProto.BFLOAT16,
}


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {
        value.name: value.type.tensor_type.elem_type
        for value in list(inferred.graph.input) + list(inferred.graph.value_info) +
        list(inferred.graph.output)
        if value.type.HasField("tensor_type")
    }
    seen: dict[tuple, tuple[str, ...]] = {}
    aliases: dict[str, str] = {}
    kept: list[onnx.NodeProto] = []
    removed = 0

    for node in model.graph.node:
        node.input[:] = [aliases.get(name, name) for name in node.input]
        inputs = tuple(node.input)
        output_type = types.get(node.output[0]) if node.output else None
        if (node.op_type in COMMUTATIVE and
                (node.op_type == "Equal" or output_type not in FLOAT_TYPES)):
            inputs = tuple(sorted(inputs))
        key = (
            node.domain,
            node.op_type,
            inputs,
            tuple(attribute.SerializeToString() for attribute in node.attribute),
            len(node.output),
        )
        prior = None if node.op_type in NONDETERMINISTIC else seen.get(key)
        if prior is not None:
            for duplicate, canonical in zip(node.output, prior):
                if duplicate and canonical:
                    aliases[duplicate] = canonical
            removed += 1
            continue
        seen[key] = tuple(node.output)
        kept.append(node)

    if not removed:
        return model, 0

    for node in kept:
        node.input[:] = [aliases.get(name, name) for name in node.input]
    for output in model.graph.output:
        output.name = aliases.get(output.name, output.name)
    del model.graph.node[:]
    model.graph.node.extend(kept)

    produced = {name for node in kept for name in node.output if name}
    retained = [value for value in model.graph.value_info if value.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained)
    model = topological_sort(model)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, removed


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    wins = []
    failures = []
    for source in sorted(args.source.glob("task*.onnx")):
        try:
            model, removed = rewrite(onnx.load(source))
            if not removed:
                continue
            before = fast_cost(source.read_bytes())
            after = fast_cost(model.SerializeToString())
            if after >= before:
                continue
            destination = args.output / source.name
            onnx.save(model, destination)
            wins.append((source.name, before, after, removed))
        except Exception as error:
            failures.append((source.name, type(error).__name__, str(error)))
    print(f"wins={len(wins)} failures={len(failures)}")
    for name, before, after, removed in wins:
        print(f"{name} {before} -> {after} removed={removed}")
    for name, kind, message in failures:
        print(f"FAIL {name} {kind}: {message}")


if __name__ == "__main__":
    main()
