#!/usr/bin/env python3
"""Fold small initializer-only ONNX subgraphs and retain only cheaper models.

The competition charges both initializer elements and intermediate tensor bytes.
For static predicates it can therefore be cheaper to materialize the final value as
an initializer, especially when the source constants become dead.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def evaluate(node: onnx.NodeProto, values: dict[str, np.ndarray]) -> np.ndarray | None:
    xs = [values[name] for name in node.input]
    if node.op_type == "Equal":
        return np.equal(xs[0], xs[1])
    if node.op_type == "GreaterOrEqual":
        return np.greater_equal(xs[0], xs[1])
    if node.op_type == "Sub":
        return np.subtract(xs[0], xs[1])
    return None


def params(model: onnx.ModelProto) -> int:
    return sum(int(np.prod(t.dims)) for t in model.graph.initializer)


def tensor_bytes(model: onnx.ModelProto) -> dict[str, int]:
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    out: dict[str, int] = {}
    for vi in list(inferred.graph.value_info) + list(inferred.graph.output):
        tt = vi.type.tensor_type
        if not tt.HasField("shape"):
            continue
        shape = [d.dim_value for d in tt.shape.dim]
        if any(d <= 0 for d in shape):
            continue
        dtype = onnx.helper.tensor_dtype_to_np_dtype(tt.elem_type)
        out[vi.name] = int(np.prod(shape)) * np.dtype(dtype).itemsize
    return out


def remove_dead_initializers(model: onnx.ModelProto) -> None:
    used = {name for n in model.graph.node for name in n.input if name}
    used.update(o.name for o in model.graph.output)
    kept = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)


def fold_model(model: onnx.ModelProto) -> tuple[onnx.ModelProto, list[str]]:
    model = onnx.ModelProto.FromString(model.SerializeToString())
    values = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    removed: list[onnx.NodeProto] = []
    labels: list[str] = []
    progress = True
    while progress:
        progress = False
        for node in model.graph.node:
            if node in removed or not node.input or not all(x in values for x in node.input):
                continue
            y = evaluate(node, values)
            if y is None or len(node.output) != 1:
                continue
            y = np.ascontiguousarray(y)
            values[node.output[0]] = y
            model.graph.initializer.append(numpy_helper.from_array(y, node.output[0]))
            removed.append(node)
            labels.append(node.op_type)
            progress = True
    if removed:
        kept = [n for n in model.graph.node if n not in removed]
        del model.graph.node[:]
        model.graph.node.extend(kept)
        remove_dead_initializers(model)
        onnx.checker.check_model(model, full_check=True)
        onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model, labels


def static_cost(model: onnx.ModelProto) -> int:
    init = {t.name for t in model.graph.initializer}
    io = {x.name for x in model.graph.input} | {x.name for x in model.graph.output}
    produced = {x for n in model.graph.node for x in n.output if x}
    mem = sum(v for k, v in tensor_bytes(model).items() if k in produced and k not in init and k not in io)
    return params(model) + mem


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=Path("tmp_restore"))
    ap.add_argument("--output-dir", type=Path, default=Path("solvers_static_fold"))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.input_dir.glob("task*.onnx")):
        before = onnx.load(path)
        after, folded = fold_model(before)
        if not folded:
            continue
        old_cost, new_cost = static_cost(before), static_cost(after)
        if new_cost < old_cost:
            out = args.output_dir / path.name
            onnx.save(after, out)
            print(f"{path.stem}: folded={folded} static_cost={old_cost}->{new_cost} saved={old_cost-new_cost}")


if __name__ == "__main__":
    main()
