#!/usr/bin/env python3
"""Trial official ONNX conversion to opset 12 and keep static-cost wins."""

from pathlib import Path
import argparse
import zipfile

import onnx

from opt_common import fast_cost


SOURCE = Path("submissions/submission_candidate_20260711_v26.zip")
OUTPUT = Path("solvers_opset12")


def prune(model: onnx.ModelProto) -> onnx.ModelProto:
    live = {value.name for value in model.graph.output}
    kept = []
    for node in reversed(model.graph.node):
        if any(output in live for output in node.output if output):
            kept.append(node)
            live.update(name for name in node.input if name)
    kept.reverse()
    del model.graph.node[:]
    model.graph.node.extend(kept)
    initializers = [value for value in model.graph.initializer if value.name in live]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    sparse = [value for value in model.graph.sparse_initializer if value.values.name in live]
    del model.graph.sparse_initializer[:]
    model.graph.sparse_initializer.extend(sparse)
    return model


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=12)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--source-dir", type=Path,
                        help="Scan task*.onnx from a directory instead of the historical ZIP")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    converted = failed = nonwinning = 0
    if args.source_dir:
        entries = ((path.name, path.read_bytes()) for path in sorted(args.source_dir.glob("task*.onnx")))
        archive = None
    else:
        archive = zipfile.ZipFile(SOURCE)
        entries = ((name, archive.read(name)) for name in archive.namelist())
    try:
        for name, raw in entries:
            model = onnx.load_model_from_string(raw)
            version = next(
                op.version for op in model.opset_import if op.domain in ("", "ai.onnx")
            )
            if version <= args.target:
                continue
            try:
                candidate = prune(onnx.version_converter.convert_version(model, args.target))
                onnx.checker.check_model(candidate, full_check=True)
                data = candidate.SerializeToString()
                if fast_cost(data) >= fast_cost(raw):
                    nonwinning += 1
                    continue
                onnx.save(candidate, args.output / name)
                converted += 1
                print(name, version, "->", args.target, fast_cost(raw), "->", fast_cost(data))
            except Exception:
                failed += 1
    finally:
        if archive is not None:
            archive.close()
    print({"converted": converted, "failed": failed, "nonwinning": nonwinning})
