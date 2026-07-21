#!/usr/bin/env python3
"""Replace contiguous integer palette Equal+Cast pairs with native OneHot."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from opt_common import fast_cost


INTEGER_TYPES = {
    TensorProto.INT8, TensorProto.INT16, TensorProto.INT32, TensorProto.INT64,
    TensorProto.UINT8, TensorProto.UINT16, TensorProto.UINT32, TensorProto.UINT64,
}
EXACT_INDEX_TYPES = INTEGER_TYPES | {TensorProto.FLOAT16, TensorProto.FLOAT}


def shape_and_type(model: onnx.ModelProto) -> tuple[dict[str, list[int]], dict[str, int]]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes: dict[str, list[int]] = {}
    types: dict[str, int] = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        tensor = value.type.tensor_type
        if not tensor.HasField("shape"):
            continue
        dims = []
        for dim in tensor.shape.dim:
            if not dim.HasField("dim_value") or dim.dim_value <= 0:
                break
            dims.append(int(dim.dim_value))
        else:
            shapes[value.name] = dims
            types[value.name] = tensor.elem_type
    return shapes, types


def layout(code: list[int], target: list[int], depth: int) -> tuple[list[int], int] | None:
    singleton = [index for index, size in enumerate(code) if size == 1]
    for count in range(len(singleton) + 1):
        for removed in itertools.combinations(singleton, count):
            squeezed = [size for index, size in enumerate(code) if index not in removed]
            if len(squeezed) + 1 != len(target):
                continue
            for axis in range(len(target)):
                candidate = squeezed[:axis] + [depth] + squeezed[axis:]
                if candidate == target:
                    return list(removed), axis
    return None


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    opset = max((item.version for item in model.opset_import if not item.domain), default=13)
    shapes, types = shape_and_type(model)
    values = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    consumers: dict[str, list[onnx.NodeProto]] = {}
    for node in model.graph.node:
        for name in node.input:
            if name:
                consumers.setdefault(name, []).append(node)

    replacements: dict[int, list[onnx.NodeProto]] = {}
    removed: set[int] = set()
    additions: list[onnx.TensorProto] = []
    changes = 0
    nodes = list(model.graph.node)
    for index, equal in enumerate(nodes):
        if equal.op_type != "Equal" or len(equal.input) != 2 or len(equal.output) != 1:
            continue
        uses = consumers.get(equal.output[0], [])
        if len(uses) != 1 or uses[0].op_type != "Cast" or len(uses[0].output) != 1:
            continue
        cast = uses[0]
        cast_index = nodes.index(cast)
        palette_names = [name for name in equal.input if name in values]
        if len(palette_names) != 1:
            continue
        palette_name = palette_names[0]
        code_name = equal.input[1] if equal.input[0] == palette_name else equal.input[0]
        palette = values[palette_name].reshape(-1)
        if palette.size < 2:
            continue
        palette_start = palette[0]
        expected_palette = palette_start + np.arange(palette.size, dtype=palette.dtype)
        if not np.array_equal(palette, expected_palette):
            continue
        code_type = types.get(code_name)
        output_type = types.get(cast.output[0])
        code_shape = shapes.get(code_name)
        target_shape = shapes.get(cast.output[0])
        if code_type not in EXACT_INDEX_TYPES or output_type is None or code_shape is None or target_shape is None:
            continue
        selected = layout(code_shape, target_shape, int(palette.size))
        if selected is None:
            continue
        squeeze_axes, axis = selected
        scalar_bridge = len(code_shape) == 1 and code_shape[0] == 1 and target_shape == [int(palette.size)]
        if scalar_bridge:
            # ORT rejects scalar OneHot indices.  Keep the singleton input,
            # create [1, depth], then remove the leading singleton.
            squeeze_axes, axis = [], 1
        stem = f"onehot_exact_{changes}"
        current = code_name
        sequence: list[onnx.NodeProto] = []
        if squeeze_axes:
            squeezed = stem + "_squeezed"
            if opset < 13:
                sequence.append(helper.make_node("Squeeze", [current], [squeezed],
                                                 axes=squeeze_axes))
            else:
                axes_name = stem + "_axes"
                additions.append(numpy_helper.from_array(np.asarray(squeeze_axes, np.int64), axes_name))
                sequence.append(helper.make_node("Squeeze", [current, axes_name], [squeezed]))
            current = squeezed
        if code_type not in {TensorProto.INT32, TensorProto.INT64}:
            indices = stem + "_indices"
            sequence.append(helper.make_node("Cast", [current], [indices], to=TensorProto.INT32))
            current = indices
            index_type = TensorProto.INT32
        else:
            index_type = code_type
        if palette_start != 0:
            offset_name = stem + "_offset"
            shifted = stem + "_shifted"
            offset_dtype = np.int64 if index_type == TensorProto.INT64 else np.int32
            additions.append(numpy_helper.from_array(np.asarray(palette_start, dtype=offset_dtype),
                                                     offset_name))
            sequence.append(helper.make_node("Sub", [current, offset_name], [shifted]))
            current = shifted
        depth_name = stem + "_depth"
        values_name = stem + "_values"
        additions.append(numpy_helper.from_array(np.asarray(palette.size, np.int32), depth_name))
        # ORT 1.24 does not implement OneHot for UINT8 values.  Build those
        # channels in FP16 and cast back; the scorer will decide whether the
        # extra live tensor is still cheaper than the Equal+Cast pair.
        onehot_type = output_type
        onehot_output = cast.output[0]
        if output_type in INTEGER_TYPES:
            onehot_type = TensorProto.FLOAT16
            onehot_output = stem + "_f16"
        if scalar_bridge:
            onehot_output = stem + "_rank2"
        output_dtype = onnx.helper.tensor_dtype_to_np_dtype(onehot_type)
        additions.append(numpy_helper.from_array(np.asarray([0, 1], dtype=output_dtype), values_name))
        sequence.append(helper.make_node("OneHot", [current, depth_name, values_name],
                                         [onehot_output], axis=axis))
        squeezed_output = onehot_output
        if scalar_bridge:
            squeezed_output = stem + "_scalar_squeezed" if output_type in INTEGER_TYPES else cast.output[0]
            if opset < 13:
                sequence.append(helper.make_node("Squeeze", [onehot_output], [squeezed_output],
                                                 axes=[0]))
            else:
                post_axes = stem + "_post_axes"
                additions.append(numpy_helper.from_array(np.asarray([0], np.int64), post_axes))
                sequence.append(helper.make_node("Squeeze", [onehot_output, post_axes],
                                                 [squeezed_output]))
        if squeezed_output != cast.output[0]:
            sequence.append(helper.make_node("Cast", [squeezed_output], [cast.output[0]],
                                             to=output_type))
        replacements[index] = sequence
        removed.update({index, cast_index})
        changes += 1

    if not changes:
        return model, 0
    rebuilt: list[onnx.NodeProto] = []
    for index, node in enumerate(nodes):
        if index in replacements:
            rebuilt.extend(replacements[index])
        if index not in removed:
            rebuilt.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend(additions)
    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    dead_outputs = {nodes[index].output[0] for index in removed if nodes[index].output}
    kept_vi = [item for item in model.graph.value_info if item.name not in dead_outputs]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model, changes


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
            raw = source.read_bytes()
            model, changes = rewrite(onnx.load_model_from_string(raw))
            if not changes:
                continue
            updated = model.SerializeToString()
            before, after = fast_cost(raw), fast_cost(updated)
            if after >= before:
                continue
            onnx.save(model, args.output / source.name)
            wins.append((source.name, before, after, changes))
        except Exception as error:
            failures.append((source.name, f"{type(error).__name__}: {error}"))
    print(f"wins={len(wins)} failures={len(failures)}")
    for row in wins:
        print(*row)
    for row in failures:
        print("FAIL", *row)


if __name__ == "__main__":
    main()
