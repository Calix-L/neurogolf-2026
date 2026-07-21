#!/usr/bin/env python3
"""Narrow chargeable INT32 arithmetic domains to INT16.

The rewrite keeps fixed-width index APIs (Gather/Scatter/Slice/Pad/Reshape
shape inputs) in their required type and inserts widening casts only at those
boundaries.  It is intentionally conservative and is used as a candidate
generator; every result must still pass the official fixed-example audit.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from opt_common import fast_cost, topological_sort


ROOT = Path(__file__).resolve().parents[1]

# Inputs whose element type is coupled to the first output's element type.
# Indices, conditions, axes, shapes, and K inputs are intentionally omitted.
COUPLED = {
    "Abs": (0,), "Add": (0, 1), "Clip": (0, 1, 2), "Concat": None,
    "Div": (0, 1), "Expand": (0,), "Gather": (0,), "GatherElements": (0,),
    "GatherND": (0,), "Identity": (0,), "Max": None, "Min": None,
    "Mod": (0, 1), "Mul": (0, 1), "Neg": (0,), "Pad": (0, 2),
    "ReduceMax": (0,), "ReduceMin": (0,), "ReduceProd": (0,),
    "ReduceSum": (0,), "Reshape": (0,), "ScatterElements": (0, 2),
    "ScatterND": (0, 2), "Slice": (0,), "Squeeze": (0,), "Sub": (0, 1),
    "Tile": (0,), "TopK": (0,), "Transpose": (0,), "Unsqueeze": (0,),
    "Where": (1, 2),
}

# ONNX 1.21's opset-14 schemas do not admit INT16 for these reductions even
# though their elementwise counterparts do.  They form explicit INT32 islands.
INT16_UNSUPPORTED_OUTPUTS = {
    "Clip", "ReduceMax", "ReduceMin", "ReduceProd", "ReduceSum", "TopK", "Where",
}


def type_map(model: onnx.ModelProto) -> dict[str, int]:
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    return {
        item.name: item.type.tensor_type.elem_type
        for item in list(graph.input) + list(graph.value_info) + list(graph.output)
        if item.type.HasField("tensor_type")
    } | {item.name: item.data_type for item in graph.initializer}


def rewrite(model: onnx.ModelProto) -> onnx.ModelProto:
    for opset in model.opset_import:
        if opset.domain in ("", "ai.onnx"):
            opset.version = max(opset.version, 14)
    original_shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in model.graph.value_info
    }
    types = type_map(model)
    producer = {output: node for node in model.graph.node for output in node.output}

    narrow = {
        name for name, dtype in types.items()
        if dtype == TensorProto.INT32
        and name in producer
        and (producer[name].op_type == "Cast" or producer[name].op_type in COUPLED)
        and producer[name].op_type not in INT16_UNSUPPORTED_OUTPUTS
    }

    # Outputs of a multi-output node are only safe when every INT32 output is
    # narrowed together (mostly relevant to TopK values vs fixed INT64 indices).
    for node in model.graph.node:
        int32_outputs = [o for o in node.output if types.get(o) == TensorProto.INT32]
        if any(o in narrow for o in int32_outputs) and not all(o in narrow for o in int32_outputs):
            narrow.difference_update(int32_outputs)

    consumers: dict[str, list[tuple[onnx.NodeProto, int]]] = defaultdict(list)
    for node in model.graph.node:
        for index, name in enumerate(node.input):
            consumers[name].append((node, index))

    # An input is type-coupled for a narrowed node if listed by COUPLED. Cast
    # has no coupled source; it changes its destination type directly.
    def coupled_indices(node: onnx.NodeProto) -> set[int]:
        spec = COUPLED.get(node.op_type, ())
        if spec is None:
            return set(range(len(node.input)))
        return {i for i in spec if i < len(node.input) and node.input[i]}

    new_nodes = []
    cast_cache: dict[tuple[str, int], str] = {}

    def cast_value(source: str, dtype: int) -> str:
        key = (source, dtype)
        if key in cast_cache:
            return cast_cache[key]
        suffix = "i16" if dtype == TensorProto.INT16 else "i32"
        output = f"{source}__narrow_{suffix}"
        new_nodes.append(helper.make_node("Cast", [source], [output], to=dtype))
        cast_cache[key] = output
        return output

    for node in model.graph.node:
        output_is_narrow = any(output in narrow for output in node.output)
        if output_is_narrow:
            if node.op_type == "Cast":
                attr = next(a for a in node.attribute if a.name == "to")
                attr.i = TensorProto.INT16
            else:
                coupled = coupled_indices(node)
                for index in coupled:
                    source = node.input[index]
                    if types.get(source) == TensorProto.INT32 and source not in narrow:
                        node.input[index] = cast_value(source, TensorProto.INT16)
                # Index/shape/axes inputs are not type-coupled to the narrowed
                # data output and must retain their API-mandated INT32 type.
                for index, source in enumerate(node.input):
                    if index not in coupled and source in narrow:
                        node.input[index] = cast_value(source, TensorProto.INT32)
        # Widen a narrowed tensor only for a consumer whose corresponding data
        # input is not part of a narrowed output domain.
        if not output_is_narrow:
            for index, source in enumerate(node.input):
                if source not in narrow:
                    continue
                node.input[index] = cast_value(source, TensorProto.INT32)
        new_nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(new_nodes)
    del model.graph.value_info[:]
    model = topological_sort(model)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    for value in model.graph.value_info:
        shape = original_shapes.get(value.name)
        if shape is None or len(shape) != len(value.type.tensor_type.shape.dim):
            continue
        dims = value.type.tensor_type.shape.dim
        if any(dim.HasField("dim_param") for dim in dims):
            for dim, size in zip(dims, shape):
                dim.ClearField("dim_param")
                dim.dim_value = size
    onnx.checker.check_model(model, full_check=True)
    return model


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", type=int)
    args = parser.parse_args()
    source = ROOT / "tmp_v55" / f"task{args.task:03d}.onnx"
    target = ROOT / "solvers_narrow_int32" / f"task{args.task:03d}.onnx"
    target.parent.mkdir(exist_ok=True)
    model = rewrite(onnx.load(source))
    onnx.save(model, target)
    print(args.task, fast_cost(source.read_bytes()), "->", fast_cost(target.read_bytes()), target)


if __name__ == "__main__":
    main()
