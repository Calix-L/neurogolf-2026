#!/usr/bin/env python3
"""Remove provably neutral arithmetic nodes from a directory of ONNX models."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, int]:
    model = onnx.ModelProto.FromString(model.SerializeToString())
    inferred = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    shapes = {}
    for vi in list(inferred.graph.input) + list(inferred.graph.value_info) + list(inferred.graph.output):
        tt = vi.type.tensor_type
        if tt.HasField("shape"):
            shapes[vi.name] = tuple(d.dim_value for d in tt.shape.dim)
    values = {t.name: numpy_helper.to_array(t) for t in model.graph.initializer}
    graph_outputs = {x.name for x in model.graph.output}
    aliases: dict[str, str] = {}
    removed = []

    def resolve(name: str) -> str:
        while name in aliases:
            name = aliases[name]
        return name

    for node in model.graph.node:
        node.input[:] = [resolve(x) for x in node.input]
        if len(node.output) != 1 or node.output[0] in graph_outputs or len(node.input) != 2:
            continue
        source = None
        if node.op_type == "Add":
            for j in (0, 1):
                v = values.get(node.input[j])
                if v is not None and np.all(v == 0):
                    source = node.input[1 - j]
                    break
        elif node.op_type == "Sub":
            v = values.get(node.input[1])
            if v is not None and np.all(v == 0):
                source = node.input[0]
        elif node.op_type in ("Mul", "Div"):
            js = (0, 1) if node.op_type == "Mul" else (1,)
            for j in js:
                v = values.get(node.input[j])
                if v is not None and np.all(v == 1):
                    source = node.input[1 - j] if node.op_type == "Mul" else node.input[0]
                    break
        # A neutral scalar/array may still broadcast its peer to a larger
        # output, so bypass only when the tensor shapes are exactly equal.
        if source is not None and shapes.get(source) == shapes.get(node.output[0]):
            aliases[node.output[0]] = resolve(source)
            removed.append(node)

    if not removed:
        return model, 0
    kept = [n for n in model.graph.node if n not in removed]
    for node in kept:
        node.input[:] = [resolve(x) for x in node.input]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    used = {x for n in kept for x in n.input if x} | graph_outputs
    initializers = [t for t in model.graph.initializer if t.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model, len(removed)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input-dir", type=Path, default=Path("tmp_restore"))
    ap.add_argument("--output-dir", type=Path, default=Path("solvers_identity_elim"))
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for p in sorted(args.input_dir.glob("task*.onnx")):
        model, count = rewrite(onnx.load(p))
        if count:
            onnx.save(model, args.output_dir / p.name)
            print(f"{p.stem}: removed {count}")


if __name__ == "__main__":
    main()
