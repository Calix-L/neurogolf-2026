#!/usr/bin/env python3
"""Fuse Cast(bool), Cast(bool), Mul into And(bool), Cast."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import onnx
from onnx import helper


def rewrite(source: Path, output: Path) -> int:
    model = onnx.load(source)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    types = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        if value.type.HasField("tensor_type"):
            types[value.name] = value.type.tensor_type.elem_type
    producers = {name: node for node in model.graph.node for name in node.output if name}
    uses = Counter(name for node in model.graph.node for name in node.input if name)
    remove_cast_outputs: set[str] = set()
    replacement: dict[int, list[onnx.NodeProto]] = {}

    for index, node in enumerate(model.graph.node):
        if node.op_type != "Mul" or len(node.input) != 2 or len(node.output) != 1:
            continue
        casts = [producers.get(name) for name in node.input]
        if any(cast is None or cast.op_type != "Cast" or len(cast.input) != 1 for cast in casts):
            continue
        if any(uses[name] != 1 for name in node.input):
            continue
        sources = [cast.input[0] for cast in casts]
        if any(types.get(name) != onnx.TensorProto.BOOL for name in sources):
            continue
        cast_types = [next((attr.i for attr in cast.attribute if attr.name == "to"), None)
                      for cast in casts]
        if cast_types[0] is None or cast_types[0] != cast_types[1]:
            continue
        if types.get(node.output[0]) != cast_types[0]:
            continue
        temp = f"{node.output[0]}__bool_and"
        replacement[index] = [
            helper.make_node("And", sources, [temp], name=f"{temp}_node"),
            helper.make_node("Cast", [temp], list(node.output), name=node.name, to=cast_types[0]),
        ]
        remove_cast_outputs.update(node.input)

    if not replacement:
        return 0
    nodes = []
    for index, node in enumerate(model.graph.node):
        if node.op_type == "Cast" and any(name in remove_cast_outputs for name in node.output):
            continue
        if index in replacement:
            nodes.extend(replacement[index])
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return len(replacement)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    produced = 0
    for source in sorted(args.source.glob("task*.onnx")):
        try:
            count = rewrite(source, args.output / source.name)
        except Exception as exc:
            print(f"{source.name}: error {type(exc).__name__}: {exc}", flush=True)
            continue
        if count:
            produced += 1
            print(f"{source.name}: fused={count}", flush=True)
    print(f"produced={produced}", flush=True)


if __name__ == "__main__":
    main()
