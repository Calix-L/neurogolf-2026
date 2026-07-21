"""Replace static ConstantOfShape nodes with equivalent initializers.

NeuroGolf charges both intermediate activation memory and initializer elements.
For a ConstantOfShape whose shape is itself stored as a small initializer, moving
the constant output into the initializer set is semantically exact and can remove
the shape initializer plus the node's scalar value parameter.  Only models whose
static proxy cost strictly decreases are written.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

from opt_common import fast_cost


ROOT = Path(__file__).resolve().parents[1]


def _constant_value(node: onnx.NodeProto) -> np.ndarray | None:
    for attr in node.attribute:
        if attr.name == "value" and attr.HasField("t"):
            value = numpy_helper.to_array(attr.t)
            if value.size == 1:
                return value.reshape(())
            return None
    return np.asarray(0.0, dtype=np.float32)


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.ModelProto.FromString(model.SerializeToString())
    init_by_name = {item.name: item for item in model.graph.initializer}
    graph_outputs = {item.name for item in model.graph.output}
    replacement_initializers: list[onnx.TensorProto] = []
    removed_outputs: set[str] = set()

    for node in model.graph.node:
        if node.op_type != "ConstantOfShape" or len(node.input) != 1 or len(node.output) != 1:
            continue
        shape_init = init_by_name.get(node.input[0])
        if shape_init is None or node.output[0] in graph_outputs or node.output[0] in init_by_name:
            continue
        shape = numpy_helper.to_array(shape_init).astype(np.int64, copy=False).reshape(-1)
        if shape.size == 0 or np.any(shape <= 0):
            continue
        value = _constant_value(node)
        if value is None:
            continue
        try:
            array = np.full(tuple(int(dim) for dim in shape), value.item(), dtype=value.dtype)
        except (MemoryError, TypeError, ValueError):
            continue
        replacement_initializers.append(numpy_helper.from_array(array, name=node.output[0]))
        removed_outputs.add(node.output[0])

    if not removed_outputs:
        return model, 0

    kept_nodes = [
        node for node in model.graph.node
        if not (node.op_type == "ConstantOfShape" and node.output and node.output[0] in removed_outputs)
    ]
    del model.graph.node[:]
    model.graph.node.extend(kept_nodes)
    model.graph.initializer.extend(replacement_initializers)

    used_inputs = {name for node in model.graph.node for name in node.input if name}
    graph_io = {item.name for item in model.graph.input} | graph_outputs
    kept_initializers = [
        item for item in model.graph.initializer
        if item.name in used_inputs or item.name in graph_io
    ]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)

    onnx.checker.check_model(model)
    model = shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model)
    return model, len(replacement_initializers)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", default="tmp_restore")
    parser.add_argument("--output", default="solvers_const_init")
    args = parser.parse_args()

    baseline = (ROOT / args.baseline).resolve()
    output = (ROOT / args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)

    improved = []
    for task in range(1, 401):
        source = baseline / f"task{task:03d}.onnx"
        if not source.is_file():
            raise SystemExit(f"missing baseline model: {source}")
        raw = source.read_bytes()
        try:
            candidate, replacements = rewrite(onnx.load_model_from_string(raw))
            if not replacements:
                continue
            candidate_raw = candidate.SerializeToString()
            before, after = int(fast_cost(raw)), int(fast_cost(candidate_raw))
            if after >= before:
                continue
            target = output / source.name
            target.write_bytes(candidate_raw)
            improved.append((task, replacements, before, after, target.relative_to(ROOT)))
        except Exception as exc:
            print(f"task{task:03d} skipped: {type(exc).__name__}: {exc}")

    print(f"wrote {len(improved)} static improvements to {output.relative_to(ROOT)}")
    for task, replacements, before, after, target in improved:
        print(f"task{task:03d}: {replacements} replacements, {before} -> {after} ({target})")


if __name__ == "__main__":
    main()
