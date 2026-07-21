#!/usr/bin/env python3
"""Mine radial signatures that the compact direct task110 table misses."""

from concurrent.futures import ProcessPoolExecutor
import os
import random
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper

sys.path[:0] = [".", "external/ARC-GEN"]
from score import convert_to_numpy
from tasks import task_484b58aa as generator


SOURCE = os.environ.get(
    "TASK110_SOURCE", "candidate_task110_direct_cropped_weight.onnx"
)
DEBUG = "/tmp/task110_direct_debug.onnx"
SEED = int(os.environ.get("TASK110_SEED", "110300000"))
SAMPLES = int(os.environ.get("TASK110_SAMPLES", "50000"))


model = onnx.load(SOURCE)
model.graph.output.extend([helper.make_tensor_value_info("hash", TensorProto.INT32, [])])
onnx.save(model, DEBUG)

truth_rules = {}
for mod in range(4, 10):
    for length in range(4, mod + 1):
        for offset in range(1, length + 1):
            item = generator.generate(
                mod=mod, length=length, offset=offset,
                rows=[], cols=[], wides=[], talls=[])
            truth_rules.setdefault(
                np.asarray(item["output"], np.uint8).tobytes(),
                mod + 16 * length + 256 * offset,
            )


def work(indices):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(DEBUG, options, providers=["CPUExecutionProvider"])
    found = {}
    wrong = 0
    for index in indices:
        random.seed(SEED + index)
        example = generator.generate()
        bench = convert_to_numpy(example)
        output, signature = session.run(["output", "hash"], {"input": bench["input"]})
        if np.array_equal(output > 0, bench["output"]):
            continue
        wrong += 1
        rule = truth_rules[np.asarray(example["output"], np.uint8).tobytes()]
        found[int(signature)] = int(rule)
    return wrong, found


if __name__ == "__main__":
    chunks = [range(worker, SAMPLES, 4) for worker in range(4)]
    with ProcessPoolExecutor(max_workers=4) as pool:
        results = list(pool.map(work, chunks))
    merged = {}
    for _, found in results:
        for key, value in found.items():
            if key in merged and merged[key] != value:
                raise RuntimeError((key, merged[key], value))
            merged[key] = value
    print("wrong", sum(x[0] for x in results))
    print("new", sorted(merged.items()))
