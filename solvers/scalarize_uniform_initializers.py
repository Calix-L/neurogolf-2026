#!/usr/bin/env python3
"""Replace uniform broadcast-only initializers by exact scalars."""

from pathlib import Path
import zipfile

import numpy as np
import onnx
from onnx import numpy_helper

from opt_common import fast_cost


SOURCE = Path("submissions/submission_candidate_20260711_v29.zip")
OUTPUT = Path("solvers_uniform_scalars")
SAFE_OPS = {
    "Add", "Sub", "Mul", "Div", "Pow", "Mod",
    "Equal", "Greater", "GreaterOrEqual", "Less", "LessOrEqual",
    "And", "Or", "Xor", "BitwiseAnd", "BitwiseOr", "BitwiseXor",
    "Min", "Max", "Mean", "Sum", "Where", "Clip",
}


def rewrite(model: onnx.ModelProto) -> tuple[onnx.ModelProto, list[tuple[str, int]]]:
    consumers = {}
    for node in model.graph.node:
        for name in node.input:
            consumers.setdefault(name, []).append(node)
    changes = []
    for init in model.graph.initializer:
        array = numpy_helper.to_array(init)
        if array.size <= 1 or not np.all(array == array.reshape(-1)[0]):
            continue
        uses = consumers.get(init.name, [])
        if not uses or any(node.op_type not in SAFE_OPS for node in uses):
            continue
        scalar = np.asarray(array.reshape(-1)[0], dtype=array.dtype)
        old_size = int(array.size)
        init.CopyFrom(numpy_helper.from_array(scalar, init.name))
        changes.append((init.name, old_size))
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    return model, changes


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    wins = failed = 0
    with zipfile.ZipFile(SOURCE) as archive:
        for name in archive.namelist():
            raw = archive.read(name)
            try:
                model, changes = rewrite(onnx.load_model_from_string(raw))
                if not changes:
                    continue
                data = model.SerializeToString()
                if fast_cost(data) >= fast_cost(raw):
                    continue
                onnx.save(model, OUTPUT / name)
                wins += 1
                print(name, fast_cost(raw), "->", fast_cost(data), changes)
            except Exception:
                failed += 1
    print({"wins": wins, "failed": failed})
