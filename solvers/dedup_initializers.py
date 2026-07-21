#!/usr/bin/env python3
"""Merge byte-identical initializers inside selected v16 task graphs."""

from pathlib import Path
import zipfile

import onnx


TASKS = (66, 90, 133, 379)


def key(value):
    clone = onnx.TensorProto()
    clone.CopyFrom(value)
    clone.name = ""
    return clone.SerializeToString()


def dedup(model):
    canonical = {}
    aliases = {}
    kept = []
    for value in model.graph.initializer:
        signature = key(value)
        if signature in canonical:
            aliases[value.name] = canonical[signature]
        else:
            canonical[signature] = value.name
            kept.append(value)
    for node in model.graph.node:
        node.input[:] = [aliases.get(name, name) for name in node.input]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    onnx.checker.check_model(model, full_check=True)
    return model, aliases


if __name__ == "__main__":
    source = Path("submissions/submission_candidate_20260711_v16.zip")
    output_dir = Path("solvers_dedup_init")
    output_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for task in TASKS:
            name = f"task{task:03d}.onnx"
            model = onnx.load_model_from_string(archive.read(name))
            model, aliases = dedup(model)
            onnx.save(model, output_dir / name)
            print(name, aliases)
