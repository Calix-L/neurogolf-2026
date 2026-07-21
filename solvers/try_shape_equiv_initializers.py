#!/usr/bin/env python3
"""Emit one-example-equivalent trials for equal-valued, differently-shaped initializers."""

from pathlib import Path
import sys
import zipfile

import numpy as np
import onnx
import onnxruntime as ort
from onnx import numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from audit_candidates import load_examples
from local_scorer import _sanitize


SOURCE = ROOT / "submissions/submission_candidate_20260711_v17.zip"
OUTPUT = ROOT / "solvers_shape_equiv_trials"


def session(model):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    options.log_severity_level = 3
    return ort.InferenceSession(_sanitize(model).SerializeToString(), options,
                                providers=["CPUExecutionProvider"])


def groups(model):
    result = {}
    for value in model.graph.initializer:
        array = numpy_helper.to_array(value)
        result.setdefault((value.data_type, array.tobytes()), []).append(value)
    return [values for values in result.values()
            if len(values) > 1 and len({tuple(value.dims) for value in values}) > 1]


def replace(model, keep, drop):
    for node in model.graph.node:
        node.input[:] = [keep if name == drop else name for name in node.input]
    values = [value for value in model.graph.initializer if value.name != drop]
    del model.graph.initializer[:]
    model.graph.initializer.extend(values)
    return model


if __name__ == "__main__":
    OUTPUT.mkdir(parents=True, exist_ok=True)
    emitted = 0
    with zipfile.ZipFile(SOURCE) as archive:
        for task in range(1, 401):
            name = f"task{task:03d}.onnx"
            raw = archive.read(name)
            baseline = onnx.load_model_from_string(raw)
            candidates = groups(baseline)
            if not candidates:
                continue
            example = load_examples(task)[0][0]
            truth = session(onnx.load_model_from_string(raw)).run(
                ["output"], {"input": example})[0]
            for values in candidates:
                for keep in values:
                    for drop in values:
                        if keep.name == drop.name:
                            continue
                        model = replace(onnx.load_model_from_string(raw), keep.name, drop.name)
                        try:
                            onnx.checker.check_model(model, full_check=True)
                            output = session(model).run(["output"], {"input": example})[0]
                        except Exception:
                            continue
                        if not np.array_equal(output, truth):
                            continue
                        path = OUTPUT / f"task{task:03d}_{keep.name}_for_{drop.name}.onnx"
                        onnx.save(model, path)
                        emitted += 1
    print({"emitted": emitted, "output": str(OUTPUT)})
