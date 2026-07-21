"""Apply safe BOOL-cast rewrites across the NeuroGolf baseline.

Rules:
1. Cast(BOOL -> FLOAT/FLOAT16) used only by ArgMax becomes UINT8.
2. Cast(BOOL -> FLOAT/FLOAT16) used only as Mul masks becomes Where using a
   scalar zero of the same floating type, then the Cast is removed.

Only models with a strictly lower static proxy cost are written. Functional and
official-style scoring remain the responsibility of ``audit_candidates.py``.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from opt_common import fast_cost


ROOT = Path(__file__).resolve().parents[1]


def _type_map(model: onnx.ModelProto) -> dict[str, int]:
    result = {}
    for value_info in list(model.graph.input) + list(model.graph.value_info) + list(model.graph.output):
        if value_info.type.HasField("tensor_type"):
            result[value_info.name] = value_info.type.tensor_type.elem_type
    for initializer in model.graph.initializer:
        result[initializer.name] = initializer.data_type
    return result


def _scalar_zero(model: onnx.ModelProto, data_type: int) -> str:
    for initializer in model.graph.initializer:
        if initializer.data_type != data_type:
            continue
        value = numpy_helper.to_array(initializer).reshape(-1)
        if value.size == 1 and float(value[0]) == 0.0:
            return initializer.name
    if data_type == TensorProto.FLOAT16:
        array = np.asarray(0, dtype=np.float16)
        suffix = "f16"
    elif data_type == TensorProto.FLOAT:
        array = np.asarray(0, dtype=np.float32)
        suffix = "f32"
    else:
        raise ValueError(f"unsupported zero type: {data_type}")
    name = f"boolcast_zero_{suffix}"
    existing = {initializer.name for initializer in model.graph.initializer}
    while name in existing:
        name += "_"
    model.graph.initializer.append(numpy_helper.from_array(array, name=name))
    return name


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, dict[str, int]]:
    model = onnx.ModelProto.FromString(model.SerializeToString())
    model = shape_inference.infer_shapes(model, strict_mode=False)
    types = _type_map(model)
    nodes = list(model.graph.node)
    consumers = {
        output: [node for node in nodes if output in node.input]
        for node in nodes for output in node.output if output
    }
    removed_cast_outputs = set()
    argmax_casts = 0
    mul_casts = 0

    for cast in nodes:
        if cast.op_type != "Cast" or not cast.input or not cast.output:
            continue
        source, cast_output = cast.input[0], cast.output[0]
        target_type = next((attribute.i for attribute in cast.attribute if attribute.name == "to"), None)
        if types.get(source) != TensorProto.BOOL or target_type not in (TensorProto.FLOAT, TensorProto.FLOAT16):
            continue
        cast_consumers = consumers.get(cast_output, [])
        if not cast_consumers:
            continue
        ops = {node.op_type for node in cast_consumers}

        if ops == {"ArgMax"}:
            cast.ClearField("attribute")
            cast.attribute.extend([helper.make_attribute("to", TensorProto.UINT8)])
            types[cast_output] = TensorProto.UINT8
            argmax_casts += 1
            continue

        if ops != {"Mul"}:
            continue
        replacements = []
        safe = True
        for mul in cast_consumers:
            inputs = list(mul.input)
            if len(inputs) != 2:
                safe = False
                break
            other = inputs[1] if inputs[0] == cast_output else inputs[0]
            if types.get(other) != target_type:
                safe = False
                break
            replacements.append((mul, other))
        if not safe:
            continue

        zero_name = _scalar_zero(model, target_type)
        for mul, other in replacements:
            mul.op_type = "Where"
            mul.ClearField("attribute")
            del mul.input[:]
            mul.input.extend([source, other, zero_name])
        removed_cast_outputs.add(cast_output)
        mul_casts += 1

    if removed_cast_outputs:
        kept_nodes = [
            node for node in model.graph.node
            if not (node.op_type == "Cast" and node.output and node.output[0] in removed_cast_outputs)
        ]
        del model.graph.node[:]
        model.graph.node.extend(kept_nodes)
        kept_value_info = [
            value_info for value_info in model.graph.value_info
            if value_info.name not in removed_cast_outputs
        ]
        del model.graph.value_info[:]
        model.graph.value_info.extend(kept_value_info)

    for value_info in model.graph.value_info:
        if value_info.name in types and types[value_info.name] == TensorProto.UINT8:
            value_info.type.tensor_type.elem_type = TensorProto.UINT8

    model = shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model)
    return model, {"argmax_casts": argmax_casts, "mul_casts": mul_casts}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="tmp_restore")
    parser.add_argument("--output", default="solvers_bool_cast")
    args = parser.parse_args()

    baseline = (ROOT / args.baseline).resolve()
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    improved = []

    for task in range(1, 401):
        source = baseline / f"task{task:03d}.onnx"
        raw = source.read_bytes()
        try:
            candidate, stats = rewrite(onnx.load_model_from_string(raw))
            if not any(stats.values()):
                continue
            candidate_raw = candidate.SerializeToString()
            before, after = int(fast_cost(raw)), int(fast_cost(candidate_raw))
            if after >= before:
                continue
            target = output / source.name
            target.write_bytes(candidate_raw)
            improved.append((task, before, after, stats, target.relative_to(ROOT)))
        except Exception as exc:
            print(f"task{task:03d} skipped: {type(exc).__name__}: {exc}")

    print(f"wrote {len(improved)} static improvements to {output.relative_to(ROOT)}")
    for task, before, after, stats, target in improved:
        print(f"task{task:03d}: {before} -> {after}, {stats} ({target})")


if __name__ == "__main__":
    main()
