#!/usr/bin/env python3
"""Remove provably identity intermediate view/cast nodes and prune constants."""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx


def signature(value: onnx.ValueInfoProto) -> tuple[int, tuple[int, ...]] | None:
    if not value.type.HasField("tensor_type"):
        return None
    tensor = value.type.tensor_type
    if not tensor.HasField("shape"):
        return None
    dims = []
    for dim in tensor.shape.dim:
        if not dim.HasField("dim_value") or dim.dim_value <= 0:
            return None
        dims.append(dim.dim_value)
    return tensor.elem_type, tuple(dims)


def rewrite(source: Path, output: Path) -> int:
    model = onnx.load(source)
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    info = {
        value.name: signature(value)
        for value in list(inferred.graph.input) + list(inferred.graph.value_info)
        + list(inferred.graph.output)
    }
    graph_outputs = {value.name for value in model.graph.output}
    aliases: dict[str, str] = {}
    remove: set[int] = set()

    def resolved(name: str) -> str:
        seen = set()
        while name in aliases and name not in seen:
            seen.add(name)
            name = aliases[name]
        return name

    for index, node in enumerate(model.graph.node):
        if len(node.input) < 1 or len(node.output) != 1 or node.output[0] in graph_outputs:
            continue
        inp, out = resolved(node.input[0]), node.output[0]
        same_signature = info.get(inp) is not None and info.get(inp) == info.get(out)
        identity = node.op_type == "Identity"
        if node.op_type in {"Reshape", "Expand", "Flatten"} and same_signature:
            identity = True
        if node.op_type == "Cast" and same_signature:
            identity = True
        if node.op_type == "Transpose":
            rank = len(info.get(inp, (0, ()))[1]) if info.get(inp) else -1
            perm = next((list(attr.ints) for attr in node.attribute if attr.name == "perm"), None)
            identity = perm == list(range(rank))
        if identity:
            aliases[out] = inp
            remove.add(index)

    if not remove:
        return 0
    nodes = []
    for index, node in enumerate(model.graph.node):
        if index in remove:
            continue
        for i, name in enumerate(node.input):
            node.input[i] = resolved(name)
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    used = {name for node in nodes for name in node.input if name}
    used.update(value.name for value in model.graph.output)
    initializers = [value for value in model.graph.initializer if value.name in used]
    sparse = [value for value in model.graph.sparse_initializer if value.values.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.sparse_initializer[:]
    model.graph.sparse_initializer.extend(sparse)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return len(remove)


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
            print(f"{source.name}: removed={count}", flush=True)
    print(f"produced={produced}", flush=True)


if __name__ == "__main__":
    main()
