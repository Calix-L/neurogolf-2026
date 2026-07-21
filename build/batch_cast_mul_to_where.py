#!/usr/bin/env python3
"""Rewrite single-use Cast(bool)->Mul masks as Where(mask, value, zero)."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


def type_map(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    result = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        if value.type.HasField("tensor_type"):
            result[value.name] = value.type.tensor_type.elem_type
    for init in inferred.graph.initializer:
        result[init.name] = init.data_type
    return result


def scalar_zero(model: onnx.ModelProto, dtype: int, cache: dict[int, str]) -> str:
    if dtype in cache:
        return cache[dtype]
    for init in model.graph.initializer:
        if init.data_type != dtype:
            continue
        array = numpy_helper.to_array(init)
        if array.size == 1 and array.reshape(-1)[0] == 0:
            cache[dtype] = init.name
            return init.name
    np_dtype = helper.tensor_dtype_to_np_dtype(dtype)
    name = f"mask_where_zero_{dtype}"
    existing = {x.name for x in model.graph.initializer}
    suffix = 0
    while name in existing:
        suffix += 1
        name = f"mask_where_zero_{dtype}_{suffix}"
    model.graph.initializer.append(numpy_helper.from_array(np.array(0, dtype=np_dtype), name))
    cache[dtype] = name
    return name


def rewrite(source: Path, output: Path) -> int:
    model = onnx.load(source)
    types = type_map(model)
    producers = {out: node for node in model.graph.node for out in node.output if out}
    uses = Counter(inp for node in model.graph.node for inp in node.input if inp)
    replacements: dict[int, onnx.NodeProto] = {}
    removable_outputs: set[str] = set()
    zero_cache: dict[int, str] = {}

    for index, node in enumerate(model.graph.node):
        if node.op_type != "Mul" or len(node.input) != 2 or len(node.output) != 1:
            continue
        for masked_index in (0, 1):
            cast = producers.get(node.input[masked_index])
            if cast is None or cast.op_type != "Cast" or len(cast.input) != 1:
                continue
            if uses[node.input[masked_index]] != 1:
                continue
            mask = cast.input[0]
            other = node.input[1 - masked_index]
            if types.get(mask) != onnx.TensorProto.BOOL:
                continue
            dtype = types.get(other)
            if dtype is None or types.get(node.output[0]) != dtype:
                continue
            cast_to = next((attr.i for attr in cast.attribute if attr.name == "to"), None)
            if cast_to != dtype:
                continue
            zero = scalar_zero(model, dtype, zero_cache)
            replacements[index] = helper.make_node(
                "Where", [mask, other, zero], list(node.output), name=node.name)
            removable_outputs.add(cast.output[0])
            break

    if not replacements:
        return 0
    new_nodes = []
    for index, node in enumerate(model.graph.node):
        if node.op_type == "Cast" and any(out in removable_outputs for out in node.output):
            continue
        new_nodes.append(replacements.get(index, node))
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, output)
    return len(replacements)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=Path("tmp_v98"))
    parser.add_argument("--output", type=Path, default=Path("solvers_batch_cast_mul_where_v98"))
    args = parser.parse_args()
    produced = 0
    for source in sorted(args.source.glob("task*.onnx")):
        output = args.output / source.name
        try:
            changed = rewrite(source, output)
        except Exception as exc:  # keep the batch moving; audit is authoritative
            print(f"{source.name}: error {type(exc).__name__}: {exc}", flush=True)
            continue
        if changed:
            produced += 1
            print(f"{source.name}: rewrites={changed}", flush=True)
    print(f"produced={produced}", flush=True)


if __name__ == "__main__":
    main()
