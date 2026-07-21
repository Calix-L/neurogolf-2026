#!/usr/bin/env python3
"""Remove optional ONNX inputs whose constants equal schema defaults."""

from pathlib import Path
import zipfile

import numpy as np
import onnx
from onnx import helper, numpy_helper

from opt_common import fast_cost
from downgrade_opset12 import prune


SOURCE = Path("submissions/submission_candidate_20260711_v27.zip")
OUTPUT = Path("solvers_omit_defaults")
REDUCE_OPS = {
    "ReduceL1", "ReduceL2", "ReduceLogSum", "ReduceLogSumExp",
    "ReduceMax", "ReduceMean", "ReduceMin", "ReduceProd", "ReduceSum",
    "ReduceSumSquare",
}


def inferred_shapes(model: onnx.ModelProto) -> dict[str, tuple[int, ...]]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    result = {}
    for value in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        tt = value.type.tensor_type
        if tt.HasField("shape") and all(d.HasField("dim_value") for d in tt.shape.dim):
            result[value.name] = tuple(d.dim_value for d in tt.shape.dim)
    return result


def constant_values(model: onnx.ModelProto) -> dict[str, np.ndarray]:
    values = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    for node in model.graph.node:
        if node.op_type != "Constant" or len(node.output) != 1:
            continue
        for attr in node.attribute:
            if attr.name == "value":
                values[node.output[0]] = numpy_helper.to_array(attr.t)
    return values


def trim_optional(inputs) -> None:
    while inputs and not inputs[-1]:
        del inputs[-1]


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, list[str]]:
    shapes = inferred_shapes(model)
    values = constant_values(model)
    opset = next(op.version for op in model.opset_import if op.domain in ("", "ai.onnx"))
    changes = []
    for node in model.graph.node:
        if node.op_type == "Pad" and len(node.input) >= 3 and node.input[2]:
            value = values.get(node.input[2])
            if value is not None and value.size == 1 and value.reshape(-1)[0] == 0:
                node.input[2] = ""
                trim_optional(node.input)
                changes.append("Pad.value=0")
        elif node.op_type == "Slice":
            if len(node.input) >= 5 and node.input[4]:
                steps = values.get(node.input[4])
                if steps is not None and steps.size and np.all(steps == 1):
                    node.input[4] = ""
                    trim_optional(node.input)
                    changes.append("Slice.steps=1")
            if len(node.input) >= 4 and node.input[3]:
                axes = values.get(node.input[3])
                starts = values.get(node.input[1]) if len(node.input) > 1 else None
                if axes is not None and starts is not None and np.array_equal(
                    axes.reshape(-1), np.arange(starts.size, dtype=axes.dtype)
                ):
                    node.input[3] = ""
                    trim_optional(node.input)
                    changes.append("Slice.axes=default")
        elif node.op_type in REDUCE_OPS and len(node.input) >= 2 and node.input[1]:
            axes = values.get(node.input[1])
            shape = shapes.get(node.input[0])
            if axes is not None and shape is not None:
                normalized = {int(x) % len(shape) for x in axes.reshape(-1)}
                if normalized == set(range(len(shape))):
                    node.input[:] = [node.input[0]]
                    changes.append(f"{node.op_type}.axes=all")
        elif node.op_type == "Squeeze" and len(node.input) >= 2 and node.input[1]:
            axes = values.get(node.input[1])
            shape = shapes.get(node.input[0])
            if axes is not None and shape is not None:
                normalized = {int(x) % len(shape) for x in axes.reshape(-1)}
                singleton = {i for i, size in enumerate(shape) if size == 1}
                if normalized == singleton:
                    node.input[:] = [node.input[0]]
                    changes.append("Squeeze.axes=all-singletons")
        elif node.op_type == "Split" and len(node.input) >= 2 and node.input[1]:
            split = values.get(node.input[1])
            shape = shapes.get(node.input[0])
            attrs = {a.name: helper.get_attribute_value(a) for a in node.attribute}
            axis = int(attrs.get("axis", 0))
            if split is not None and shape is not None and split.size == len(node.output):
                axis %= len(shape)
                parts = split.reshape(-1)
                if np.all(parts == parts[0]) and int(parts.sum()) == shape[axis]:
                    node.input[:] = [node.input[0]]
                    if opset >= 18 and not any(a.name == "num_outputs" for a in node.attribute):
                        node.attribute.append(helper.make_attribute("num_outputs", len(node.output)))
                    changes.append("Split.equal-parts")
    model = prune(model)
    onnx.checker.check_model(model, full_check=True)
    return model, changes


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    wins = changed = failed = 0
    with zipfile.ZipFile(SOURCE) as archive:
        for name in archive.namelist():
            raw = archive.read(name)
            try:
                model, changes = rewrite(onnx.load_model_from_string(raw))
                if not changes:
                    continue
                changed += 1
                data = model.SerializeToString()
                if fast_cost(data) >= fast_cost(raw):
                    continue
                onnx.save(model, OUTPUT / name)
                wins += 1
                print(name, fast_cost(raw), "->", fast_cost(data), sorted(set(changes)))
            except Exception:
                failed += 1
    print({"changed": changed, "wins": wins, "failed": failed})
