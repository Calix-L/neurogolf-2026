#!/usr/bin/env python3
"""Find cheap spatial/color rules that win under fractional task scoring.

Color maps are learned from the public train examples only.  Test and arc-gen
examples are used only as an out-of-sample estimate, not to choose map entries.
"""
from __future__ import annotations

import json
import math
from collections import Counter
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent
BASELINE_INDEX = ROOT / "audit_all_solver_history_vs_v195_index.json"


def variants(grid: np.ndarray) -> dict[str, np.ndarray]:
    return {
        "identity": grid,
        "transpose": grid.T,
        "flip_h": grid[:, ::-1],
        "flip_v": grid[::-1, :],
        "rot90": np.rot90(grid, 1),
        "rot180": np.rot90(grid, 2),
        "rot270": np.rot90(grid, 3),
        "anti_transpose": np.rot90(grid.T, 2),
    }


def learn_map(train: list[dict], transform: str) -> tuple[int, ...] | None:
    evidence = [Counter() for _ in range(10)]
    for example in train:
        source = variants(np.asarray(example["input"], dtype=np.uint8))[transform]
        target = np.asarray(example["output"], dtype=np.uint8)
        if source.shape != target.shape:
            return None
        for left, right in zip(source.ravel(), target.ravel()):
            evidence[int(left)][int(right)] += 1
    mapping = []
    for color, counts in enumerate(evidence):
        mapping.append(counts.most_common(1)[0][0] if counts else color)
    return tuple(mapping)


def accuracy(examples: list[dict], transform: str, mapping: tuple[int, ...]) -> tuple[int, int]:
    right = 0
    for example in examples:
        source = variants(np.asarray(example["input"], dtype=np.uint8))[transform]
        target = np.asarray(example["output"], dtype=np.uint8)
        if source.shape == target.shape:
            actual = np.take(np.asarray(mapping, dtype=np.uint8), source)
            right += int(np.array_equal(actual, target))
    return right, len(examples)


def main() -> None:
    index = json.loads(BASELINE_INDEX.read_text())
    baseline = {
        int(task): max(1.0, 25.0 - math.log(max(1, row["static_cost"])))
        for task, row in index["baseline"].items()
        if row.get("static_cost") is not None
    }
    rows = []
    base_points = 25.0 - math.log(10.0)  # ten-entry Gather/channel map
    for task in range(1, 401):
        data = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
        train = data.get("train", [])
        heldout = data.get("test", []) + data.get("arc-gen", [])
        for transform in variants(np.zeros((2, 3), dtype=np.uint8)):
            mapping = learn_map(train, transform)
            if mapping is None:
                continue
            right, total = accuracy(heldout, transform, mapping)
            if not total:
                continue
            fraction = right / total
            expected = base_points * fraction
            gain = expected - baseline.get(task, 0.0)
            if gain > 0:
                rows.append({
                    "task": task,
                    "transform": transform,
                    "mapping": mapping,
                    "right": right,
                    "total": total,
                    "fraction": fraction,
                    "expected_points_cost10": expected,
                    "baseline_points_v195": baseline.get(task),
                    "predicted_gain": gain,
                })
    rows.sort(key=lambda row: row["predicted_gain"], reverse=True)
    out = ROOT / "fractional_cheap_rule_hits.json"
    out.write_text(json.dumps(rows, indent=2) + "\n")
    print(f"hits={len(rows)} output={out.name}")
    for row in rows[:40]:
        print(
            f"task{row['task']:03d} {row['transform']:<14} "
            f"acc={row['right']}/{row['total']}={row['fraction']:.4f} "
            f"expected={row['expected_points_cost10']:.3f} "
            f"baseline={row['baseline_points_v195']:.3f} "
            f"gain={row['predicted_gain']:+.3f} map={row['mapping']}"
        )


if __name__ == "__main__":
    main()
