#!/usr/bin/env python3
"""Find high-value Identity/Transpose plus deterministic color-map rules."""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

from solvers.opt_common import fast_cost

ROOT = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v252_exact_rolling"
OUT = ROOT / "solvers_fractional_direct_maps"


def pts(cost: int) -> float:
    return max(1.0, 25.0 - math.log(max(1, cost)))


def variants(grid: np.ndarray):
    yield "identity", grid
    yield "transpose", grid.T


def candidate_maps(examples: list[dict], transform: str) -> list[tuple[int, ...]]:
    pools = [examples[: max(1, len(examples) // 50)], examples]
    found: set[tuple[int, ...]] = set()
    for pool in pools:
        evidence = [Counter() for _ in range(10)]
        for ex in pool:
            source = np.asarray(ex["input"], dtype=np.uint8)
            if transform == "transpose":
                source = source.T
            target = np.asarray(ex["output"], dtype=np.uint8)
            if source.shape != target.shape:
                continue
            for left, right in zip(source.ravel(), target.ravel()):
                evidence[int(left)][int(right)] += 1
        mapping = tuple(c.most_common(1)[0][0] if c else i for i, c in enumerate(evidence))
        found.add(mapping)
    # Every single-example deterministic mapping is another robust hypothesis.
    for ex in examples:
        source = np.asarray(ex["input"], dtype=np.uint8)
        if transform == "transpose":
            source = source.T
        target = np.asarray(ex["output"], dtype=np.uint8)
        if source.shape != target.shape:
            continue
        pairs: dict[int, int] = {}
        valid = True
        for left, right in zip(source.ravel(), target.ravel()):
            left, right = int(left), int(right)
            if left in pairs and pairs[left] != right:
                valid = False
                break
            pairs[left] = right
        if valid:
            found.add(tuple(pairs.get(i, i) for i in range(10)))
    return sorted(found)


def accuracy(examples: list[dict], transform: str, mapping: tuple[int, ...]) -> tuple[int, int]:
    right = 0
    lut = np.asarray(mapping, dtype=np.uint8)
    for ex in examples:
        source = np.asarray(ex["input"], dtype=np.uint8)
        if transform == "transpose":
            source = source.T
        target = np.asarray(ex["output"], dtype=np.uint8)
        right += int(source.shape == target.shape and np.array_equal(lut[source], target))
    return right, len(examples)


def is_permutation(mapping: tuple[int, ...]) -> bool:
    return sorted(mapping) == list(range(10))


def theoretical_cost(transform: str, mapping: tuple[int, ...]) -> int:
    identity = mapping == tuple(range(10))
    if identity:
        return 0
    if transform == "identity" and is_permutation(mapping):
        return 10
    return 100


def make_model(transform: str, mapping: tuple[int, ...], path: Path) -> None:
    shape = [1, 10, 30, 30]
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, shape)
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, shape)
    identity = mapping == tuple(range(10))
    nodes, inits = [], []
    if identity:
        if transform == "identity":
            nodes = [helper.make_node("Identity", ["input"], ["output"])]
        else:
            nodes = [helper.make_node("Transpose", ["input"], ["output"], perm=[0, 1, 3, 2])]
    elif transform == "identity" and is_permutation(mapping):
        # Gather output channel o reads the input channel whose logical color is
        # mapped to o, i.e. the inverse permutation.
        inverse = np.argsort(np.asarray(mapping, dtype=np.int64))
        inits = [numpy_helper.from_array(inverse, "indices")]
        nodes = [helper.make_node("Gather", ["input", "indices"], ["output"], axis=1)]
    else:
        weights = np.zeros((10, 10), dtype=np.float32)
        for source, target in enumerate(mapping):
            weights[source, target] = 1.0
        inits = [numpy_helper.from_array(weights, "weights")]
        equation = "nchw,ck->nkhw" if transform == "identity" else "nchw,ck->nkwh"
        nodes = [helper.make_node("Einsum", ["input", "weights"], ["output"], equation=equation)]
    graph = helper.make_graph(nodes, "fractional_direct_map", [inp], [out], inits)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, path)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    hits = []
    for task in range(1, 401):
        data = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
        examples = [ex for split in ("train", "test", "arc-gen") for ex in data.get(split, [])
                    if ex.get("input") and ex.get("output") and
                    max(len(ex["input"]), len(ex["input"][0]), len(ex["output"]),
                        len(ex["output"][0])) <= 30]
        base_cost = int(fast_cost((BASE / f"task{task:03d}.onnx").read_bytes()))
        base_points = pts(base_cost)
        for transform in ("identity", "transpose"):
            for mapping in candidate_maps(examples, transform):
                right, total = accuracy(examples, transform, mapping)
                cost = theoretical_cost(transform, mapping)
                expected = pts(cost) * right / total
                gain = expected - base_points
                if gain < 0.2:
                    continue
                hits.append({"task": task, "transform": transform, "mapping": mapping,
                             "right": right, "total": total, "fraction": right / total,
                             "theoretical_cost": cost, "baseline_cost": base_cost,
                             "baseline_points": base_points, "expected_points": expected,
                             "expected_gain": gain})
    hits.sort(key=lambda x: (-x["expected_gain"], x["task"], x["theoretical_cost"]))
    # Emit the best distinct hypothesis for each task.
    chosen = []
    seen = set()
    for row in hits:
        if row["task"] in seen:
            continue
        seen.add(row["task"])
        path = OUT / f"task{row['task']:03d}_{row['transform']}_c{row['theoretical_cost']}.onnx"
        make_model(row["transform"], tuple(row["mapping"]), path)
        row["path"] = str(path.relative_to(ROOT))
        row["actual_fast_cost"] = int(fast_cost(path.read_bytes()))
        chosen.append(row)
    report = {"baseline": BASE.name, "hit_count": len(hits), "task_count": len(chosen),
              "chosen": chosen, "hits": hits}
    (ROOT / "fractional_direct_map_hits.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"tasks={len(chosen)} hypotheses={len(hits)}")
    for row in chosen:
        print(f"task{row['task']:03d} {row['expected_gain']:+.4f} "
              f"acc={row['right']}/{row['total']} cost={row['baseline_cost']}->"
              f"{row['actual_fast_cost']} {row['transform']} {tuple(row['mapping'])}")


if __name__ == "__main__":
    main()
