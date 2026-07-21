#!/usr/bin/env python3
"""Demote internal INT32 dataflow to INT16, restoring legal index inputs.

The pass is intentionally driven by the types in the original inferred graph.
It keeps ONNX index/shape inputs as INT32 and inserts boundary casts only when
an internal value feeding such an input has been demoted.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


# Input positions that ONNX Runtime requires to be INT32/INT64.  Reduce axes
# are included for opset variants where axes is an input rather than an attr.
FORCED_INDEX_INPUTS = {
    "Reshape": {1}, "Expand": {1}, "Tile": {1}, "ConstantOfShape": {0},
    "Gather": {1}, "GatherElements": {1}, "GatherND": {1},
    "Scatter": {1}, "ScatterElements": {1}, "ScatterND": {1},
    "Slice": {1, 2, 3, 4}, "Pad": {1}, "TopK": {1},
    "Squeeze": {1}, "Unsqueeze": {1}, "OneHot": {0, 1},
    "Resize": {3},
    "ReduceMax": {1}, "ReduceMin": {1}, "ReduceMean": {1},
    "ReduceSum": {1}, "ReduceProd": {1}, "ReduceL1": {1},
    "ReduceL2": {1}, "ReduceLogSum": {1}, "ReduceLogSumExp": {1},
    "ReduceSumSquare": {1},
}

# ORT 1.24's ReduceSum kernel does not accept INT16.  Keep this operation in
# INT32, then cast its (usually tiny) result back into the demoted dataflow.
FORCED_INT32_DATA_INPUTS = {
    "ReduceSum": {0},
    "ReduceMin": {0},
    "ReduceMax": {0},
    "Where": {1, 2},
    "TopK": {0},
    "Clip": {0, 1, 2},
}


def type_map(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    result = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        if value.type.HasField("tensor_type"):
            result[value.name] = value.type.tensor_type.elem_type
    for value in inferred.graph.initializer:
        result[value.name] = value.data_type
    return result


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, dict[str, int]]:
    model = onnx.ModelProto.FromString(model.SerializeToString())
    original_types = type_map(model)
    initializers = {value.name: value for value in model.graph.initializer}
    produced_int32 = {
        output
        for node in model.graph.node
        for output in node.output
        if original_types.get(output) == TensorProto.INT32
    }

    kept_int32_outputs = {
        output
        for node in model.graph.node
        if node.op_type in FORCED_INT32_DATA_INPUTS
        for output in node.output
        if original_types.get(output) == TensorProto.INT32
    }

    # Add post-op INT16 aliases for kernels that must execute in INT32.
    post_aliases = {name: name + "__post_i16" for name in kept_int32_outputs}
    for node in model.graph.node:
        if node.op_type in FORCED_INT32_DATA_INPUTS:
            continue
        forced = FORCED_INDEX_INPUTS.get(node.op_type, set())
        for i, name in enumerate(node.input):
            if name in post_aliases and i not in forced:
                node.input[i] = post_aliases[name]

    # Clone INT32 constants as INT16 only for ordinary data inputs.  Originals
    # remain available for index/shape positions without an extra runtime cast.
    cloned: dict[str, str] = {}
    extra_initializers = []
    for node in model.graph.node:
        forced = FORCED_INDEX_INPUTS.get(node.op_type, set()) | FORCED_INT32_DATA_INPUTS.get(node.op_type, set())
        for i, name in enumerate(node.input):
            if i in forced or original_types.get(name) != TensorProto.INT32 or name not in initializers:
                continue
            if name not in cloned:
                clone_name = name + "__i16"
                array = numpy_helper.to_array(initializers[name]).astype(np.int16)
                extra_initializers.append(numpy_helper.from_array(array, clone_name))
                cloned[name] = clone_name
            node.input[i] = cloned[name]
    model.graph.initializer.extend(extra_initializers)

    # Cast nodes are the only ordinary source of new demotable INT32 tensors
    # in task366.  ReduceSum outputs are deliberately retained as INT32.
    changed_casts = 0
    for node in model.graph.node:
        if not any(
            original_types.get(output) == TensorProto.INT32 and output not in kept_int32_outputs
            for output in node.output
        ):
            continue
        if node.op_type == "Cast":
            attr = next((a for a in node.attribute if a.name == "to"), None)
            if attr is None or attr.i != TensorProto.INT32:
                raise RuntimeError(f"unexpected INT32 source node: {node.op_type} {node.name}")
            attr.i = TensorProto.INT16
            changed_casts += 1

    # Restore INT32 immediately at index/shape boundaries.
    demoted_values = (produced_int32 - kept_int32_outputs) | set(post_aliases.values())
    new_nodes = []
    boundary_casts = 0
    for node in model.graph.node:
        forced = FORCED_INDEX_INPUTS.get(node.op_type, set()) | FORCED_INT32_DATA_INPUTS.get(node.op_type, set())
        for i in sorted(forced):
            if i >= len(node.input):
                continue
            name = node.input[i]
            if name not in demoted_values:
                continue
            restored = f"{name}__index_i32_{boundary_casts}"
            new_nodes.append(helper.make_node("Cast", [name], [restored], to=TensorProto.INT32))
            node.input[i] = restored
            boundary_casts += 1
        new_nodes.append(node)
        for output in node.output:
            if output in post_aliases:
                new_nodes.append(helper.make_node(
                    "Cast", [output], [post_aliases[output]], to=TensorProto.INT16
                ))
    del model.graph.node[:]
    model.graph.node.extend(new_nodes)

    # Drop unused originals/clones and stale inferred metadata before reinfer.
    used = {name for node in model.graph.node for name in node.input if name}
    kept = [value for value in model.graph.initializer if value.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    for i, node in enumerate(model.graph.node):
        if not node.name:
            node.name = f"demote_{i}_{node.op_type}"
    onnx.checker.check_model(model, full_check=True)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, {
        "changed_source_casts": changed_casts,
        "boundary_casts": boundary_casts,
        "int16_initializer_clones": len(extra_initializers),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    model, stats = rewrite(onnx.load(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, args.output)
    print(args.output, stats)


if __name__ == "__main__":
    main()
