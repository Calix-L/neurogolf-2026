#!/usr/bin/env python3
"""Replace pure singleton-axis Reshapes with Squeeze/Unsqueeze.

The NeuroGolf parameter metric counts tensor-valued shape inputs but does not
count ordinary integer attributes.  On opset <= 12 this therefore removes the
shape tensor entirely; on newer opsets it still helps when the axes tensor is
smaller than the target shape tensor.
"""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

from downgrade_opset12 import prune
from opt_common import fast_cost


def static_shapes(model: onnx.ModelProto) -> dict[str, tuple[int, ...]]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    result: dict[str, tuple[int, ...]] = {}
    values = list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output)
    for value in values:
        tensor = value.type.tensor_type
        if not tensor.HasField("shape"):
            continue
        dims: list[int] = []
        for dim in tensor.shape.dim:
            if not dim.HasField("dim_value") or dim.dim_value <= 0:
                break
            dims.append(int(dim.dim_value))
        else:
            result[value.name] = tuple(dims)
    return result


def removed_singletons(source: tuple[int, ...], target: tuple[int, ...]) -> list[int] | None:
    count = len(source) - len(target)
    if count <= 0:
        return None
    singleton = [index for index, size in enumerate(source) if size == 1]
    for axes in itertools.combinations(singleton, count):
        selected = set(axes)
        if tuple(size for index, size in enumerate(source) if index not in selected) == target:
            return list(axes)
    return None


def inserted_singletons(source: tuple[int, ...], target: tuple[int, ...]) -> list[int] | None:
    count = len(target) - len(source)
    if count <= 0:
        return None
    singleton = [index for index, size in enumerate(target) if size == 1]
    for axes in itertools.combinations(singleton, count):
        selected = set(axes)
        if tuple(size for index, size in enumerate(target) if index not in selected) == source:
            return list(axes)
    return None


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, list[str]]:
    shapes = static_shapes(model)
    opset = next(item.version for item in model.opset_import if item.domain in ("", "ai.onnx"))
    nodes = list(model.graph.node)
    rebuilt: list[onnx.NodeProto] = []
    changes: list[str] = []
    created_axes: list[onnx.TensorProto] = []

    existing_names = {item.name for item in model.graph.initializer}
    existing_names.update(output for node in nodes for output in node.output)

    def axes_input(node: onnx.NodeProto, axes: list[int]) -> str:
        stem = (node.output[0] or "singleton") + "__axes"
        name = stem
        serial = 1
        while name in existing_names:
            serial += 1
            name = f"{stem}_{serial}"
        existing_names.add(name)
        created_axes.append(numpy_helper.from_array(np.asarray(axes, dtype=np.int64), name=name))
        return name

    for node in nodes:
        if node.op_type != "Reshape" or len(node.input) < 2 or len(node.output) != 1:
            rebuilt.append(node)
            continue
        source = shapes.get(node.input[0])
        target = shapes.get(node.output[0])
        if source is None or target is None:
            rebuilt.append(node)
            continue
        op_type: str | None = None
        axes: list[int] | None = None
        if len(source) > len(target):
            op_type, axes = "Squeeze", removed_singletons(source, target)
        elif len(target) > len(source):
            op_type, axes = "Unsqueeze", inserted_singletons(source, target)
        if op_type is None or not axes:
            rebuilt.append(node)
            continue

        inputs = [node.input[0]]
        kwargs = {}
        if opset >= 13:
            inputs.append(axes_input(node, axes))
        else:
            kwargs["axes"] = axes
        replacement = helper.make_node(
            op_type,
            inputs,
            list(node.output),
            name=node.name,
            doc_string=node.doc_string,
            **kwargs,
        )
        rebuilt.append(replacement)
        changes.append(f"{op_type}:{','.join(map(str, axes))}")

    if not changes:
        return model, changes
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend(created_axes)
    model = prune(model)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, changes


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    changed = wins = failed = 0
    for source in sorted(args.source.glob("task*.onnx")):
        raw = source.read_bytes()
        try:
            model, changes = rewrite(onnx.load_model_from_string(raw))
        except Exception as error:
            failed += 1
            print("FAIL", source.name, type(error).__name__, error)
            continue
        if not changes:
            continue
        changed += 1
        updated = model.SerializeToString()
        before, after = fast_cost(raw), fast_cost(updated)
        print(source.name, before, after, len(changes), sorted(set(changes)))
        if after < before:
            onnx.save(model, args.output / source.name)
            wins += 1
    print({"changed": changed, "wins": wins, "failed": failed})


if __name__ == "__main__":
    main()
