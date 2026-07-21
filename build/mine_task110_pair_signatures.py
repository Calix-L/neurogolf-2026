#!/usr/bin/env python3
"""Mine a collision-resistant pair of compact task110 radial signatures."""

from concurrent.futures import ProcessPoolExecutor
import json
import os
import random
import sys

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper

sys.path[:0] = [".", "external/ARC-GEN"]
from score import convert_to_numpy
from tasks import task_484b58aa as generator


SOURCE = os.environ.get(
    "TASK110_SOURCE", "candidate_task110_direct_cropped_weight.onnx"
)
DEBUG = "/tmp/task110_pair_debug.onnx"
OUTPUT = os.environ.get("TASK110_PAIR_OUTPUT", "task110_pair_signatures.json")
SEED = int(os.environ.get("TASK110_SEED", "110600000"))
SAMPLES = int(os.environ.get("TASK110_SAMPLES", "500000"))
WORKERS = int(os.environ.get("TASK110_WORKERS", "8"))

# Deliberately unrelated to the first learned hash projection.
ALT_WEIGHT = np.asarray([
    -61, 17, 43, -29, 73, -7, 31, -47, 59,
    11, -53, 37, 19, -71, 5, 67, -23, 41,
    -13, 79, -31, 47, 7, -59, 29, 53, -41,
    71, -17, 13, -67, 23, 61, -37, -5, 83,
], dtype=np.int8).reshape(1, 1, 9, 4)


model = onnx.load(SOURCE)
model.graph.output.extend([
    helper.make_tensor_value_info("hash", TensorProto.INT32, []),
    helper.make_tensor_value_info("summary", TensorProto.UINT8, [1, 1, 9, 4]),
])
onnx.save(model, DEBUG)


def packed_rule(example):
    # Fresh ARC-GEN uses the native radial family (colors=None).
    output = np.asarray(example["output"], dtype=np.uint8)
    for mod in range(4, 10):
        for length in range(4, mod + 1):
            for offset in range(1, length + 1):
                probe = generator.generate(
                    mod=mod, length=length, offset=offset,
                    rows=[], cols=[], wides=[], talls=[])
                if np.array_equal(output, np.asarray(probe["output"], dtype=np.uint8)):
                    return mod + 16 * length + 256 * offset
    raise RuntimeError("unrecognized radial output")


# Avoid rebuilding the truth dictionary in the hot loop.
TRUTH_RULES = {}
for _mod in range(4, 10):
    for _length in range(4, _mod + 1):
        for _offset in range(1, _length + 1):
            _item = generator.generate(
                mod=_mod, length=_length, offset=_offset,
                rows=[], cols=[], wides=[], talls=[])
            TRUTH_RULES[np.asarray(_item["output"], np.uint8).tobytes()] = (
                _mod + 16 * _length + 256 * _offset
            )


def work(indices):
    options = ort.SessionOptions()
    options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(DEBUG, options, providers=["CPUExecutionProvider"])
    found = {}
    collisions = []
    for index in indices:
        random.seed(SEED + index)
        example = generator.generate()
        bench = convert_to_numpy(example)
        hash1, summary = session.run(["hash", "summary"], {"input": bench["input"]})
        hash2 = int(np.sum(summary.astype(np.int32) * ALT_WEIGHT.astype(np.int32)))
        rule = int(TRUTH_RULES[np.asarray(example["output"], np.uint8).tobytes()])
        key = (int(hash1), hash2)
        previous = found.get(key)
        if previous is not None and previous != rule:
            collisions.append((key, previous, rule))
        found[key] = rule
    return found, collisions


if __name__ == "__main__":
    chunks = [range(worker, SAMPLES, WORKERS) for worker in range(WORKERS)]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(work, chunks))
    merged = {}
    collisions = []
    for found, local_collisions in results:
        collisions.extend(local_collisions)
        for key, rule in found.items():
            previous = merged.get(key)
            if previous is not None and previous != rule:
                collisions.append((key, previous, rule))
            merged[key] = rule
    payload = {
        "source": SOURCE,
        "seed": SEED,
        "samples": SAMPLES,
        "alt_weight": ALT_WEIGHT.reshape(-1).astype(int).tolist(),
        "unique_pairs": len(merged),
        "collisions": collisions[:100],
        "entries": [[key[0], key[1], rule] for key, rule in sorted(merged.items())],
    }
    with open(OUTPUT, "w") as stream:
        json.dump(payload, stream, separators=(",", ":"))
    print(json.dumps({
        "output": OUTPUT,
        "samples": SAMPLES,
        "unique_pairs": len(merged),
        "collisions": len(collisions),
    }, separators=(",", ":")))
