#!/usr/bin/env python3
"""Extend task110's compact direct radial lookup with mined missing signatures."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


SOURCE = Path("candidate_task110_direct_cropped_weight.onnx")
OUTPUT = Path("candidate_task110_direct_hash_repair.onnx")

# Mined from 50,000 independent ARC-GEN samples (seed 110_300_000).
REPAIRS = {
    -464: 921,
    49: 326,
    135: 871,
    163: 324,
    202: 837,
    298: 325,
    368: 327,
    385: 324,
    407: 839,
    423: 837,
    435: 838,
    618: 581,
    651: 839,
    655: 329,
    684: 1417,
    699: 328,
    740: 327,
    777: 327,
    837: 581,
    844: 840,
    879: 839,
    928: 1093,
    987: 839,
    999: 393,
    1057: 409,
    1068: 841,
    1093: 581,
    1091: 581,
    1144: 1093,
    1172: 1093,
    1237: 393,
    1246: 2457,
    1262: 1945,
    1267: 358,
    1303: 1689,
    1308: 631,
    1521: 633,
    1715: 1094,
    1825: 584,
    1972: 1096,
    2255: 1094,
    3185: 665,
    3267: 665,
}


def main() -> None:
    model = onnx.load(SOURCE)
    initializers = {item.name: item for item in model.graph.initializer}
    hashes = numpy_helper.to_array(initializers["radial_hashes"]).astype(np.int32)
    rules = numpy_helper.to_array(initializers["packed_rules"]).astype(np.int32)
    table = {int(key): int(value) for key, value in zip(hashes, rules)}
    for key, value in REPAIRS.items():
        previous = table.get(key)
        if previous is not None and previous != value:
            raise RuntimeError(f"conflicting rule for hash {key}: {previous} != {value}")
        table[key] = value
    keys = np.asarray(sorted(table), dtype=np.int32)
    values = np.asarray([table[int(key)] for key in keys], dtype=np.int32)
    initializers["radial_hashes"].CopyFrom(
        numpy_helper.from_array(keys, "radial_hashes")
    )
    initializers["packed_rules"].CopyFrom(
        numpy_helper.from_array(values, "packed_rules")
    )
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
