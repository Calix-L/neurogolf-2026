#!/usr/bin/env python3
"""Build task110 with a collision-resistant two-projection radial signature."""

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SOURCE = Path("candidate_task110_direct_cropped_weight.onnx")
SIGNATURES = Path("task110_pair_signatures_500k.json")
OUTPUT = Path("candidate_task110_pair_hash.onnx")
SCALE = 4096
FIXED_REPAIRS = {2967457: 409}


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    payload = json.loads(SIGNATURES.read_text())
    if payload["collisions"]:
        raise RuntimeError("pair-signature corpus contains conflicting rules")

    alt_weight = np.asarray(payload["alt_weight"], dtype=np.int8).reshape(1, 1, 9, 4)
    combined = []
    rules = []
    seen = {}
    for hash1, hash2, rule in payload["entries"]:
        key = int(hash1) * SCALE + int(hash2)
        previous = seen.get(key)
        if previous is not None and previous != int(rule):
            raise RuntimeError(f"combined-signature collision: {key}")
        seen[key] = int(rule)
    for key, rule in FIXED_REPAIRS.items():
        previous = seen.get(key)
        if previous is not None and previous != rule:
            raise RuntimeError(f"fixed-signature collision: {key}")
        seen[key] = rule
    for key in sorted(seen):
        combined.append(key)
        rules.append(seen[key])

    remove = {"radial_hashes", "packed_rules"}
    kept = [item for item in graph.initializer if item.name not in remove]
    kept.extend([
        numpy_helper.from_array(alt_weight, "alt_hash_w"),
        numpy_helper.from_array(np.asarray(SCALE, dtype=np.int32), "hash_scale"),
        numpy_helper.from_array(np.asarray(combined, dtype=np.int32), "radial_hashes"),
        numpy_helper.from_array(np.asarray(rules, dtype=np.int32), "packed_rules"),
    ])
    del graph.initializer[:]
    graph.initializer.extend(kept)

    nodes = list(graph.node)
    equal_index = next(
        index for index, node in enumerate(nodes)
        if list(node.output) == ["radial_matches"]
    )
    nodes[equal_index:equal_index + 1] = [
        helper.make_node("ConvInteger", ["summary", "alt_hash_w"], ["alt_hash4"]),
        helper.make_node("Squeeze", ["alt_hash4"], ["alt_hash"]),
        helper.make_node("Mul", ["hash", "hash_scale"], ["scaled_hash"]),
        helper.make_node("Add", ["scaled_hash", "alt_hash"], ["pair_hash"]),
        helper.make_node("Equal", ["pair_hash", "radial_hashes"], ["radial_matches"]),
    ]
    del graph.node[:]
    graph.node.extend(nodes)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
