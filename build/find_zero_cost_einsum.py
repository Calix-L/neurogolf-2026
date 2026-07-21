#!/usr/bin/env python3
"""Search parameter-free one-node Einsum programs over the 400 fixed tasks."""

from __future__ import annotations

import argparse
import itertools
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parent


def encode(grid: list[list[int]]) -> np.ndarray:
    out = np.zeros((1, 10, 30, 30), np.float32)
    for row, values in enumerate(grid):
        for col, color in enumerate(values):
            out[0, color, row, col] = 1
    return out


def equations() -> list[str]:
    operands = []
    # Batch is never transformed. Channel is either preserved or contracted;
    # spatial axes can be output coordinates or one shared reduction axis.
    for channel in ("c", "k"):
        for spatial in itertools.permutations("hwxy", 2):
            operands.append("n" + channel + "".join(spatial))
    found = set()
    for left, right in itertools.product(operands, repeat=2):
        equation = f"{left},{right}->nchw"
        all_labels = left + right
        if not all(all_labels.count(label) for label in "nchw"):
            continue
        # Keep the scan practical and the resulting model suitable for the
        # full-submission runtime limit. Known zero-cost solutions need at most
        # one reduction label (task067 reduces only the color axis).
        if len(set(all_labels) - set("nchw")) > 1:
            continue
        # A reduction label may occur in only one operand (for example task067
        # sums the color axis of its transposed gating operand).
        # A label may not occur twice in one operand under this search family.
        found.add(equation)
    return sorted(found)


def load_examples(task: int):
    data = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
    return [example for split in ("train", "test", "arc-gen") for example in data.get(split, [])]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--start", type=int, default=1)
    parser.add_argument("--end", type=int, default=400)
    parser.add_argument("--tasks", help="Comma-separated task ids; overrides start/end")
    parser.add_argument("--max-reduction-labels", type=int, default=1)
    parser.add_argument("--arity", type=int, choices=(2, 3), default=2)
    parser.add_argument("--output", default="zero_cost_einsum_hits.json")
    args = parser.parse_args()
    candidates = equations()
    if args.arity == 3:
        compact_operands = ("nchw", "ncwh", "nkhw", "nkwh")
        candidates = sorted({f"{a},{b},{c}->nchw"
                             for a, b, c in itertools.product(compact_operands, repeat=3)
                             if all((a + b + c).count(label) for label in "nchw")})
    if args.arity == 2 and args.max_reduction_labels != 1:
        # Rebuild the broader family inline; equations() deliberately defaults
        # to the fast, known-useful one-reduction scan.
        operands = ["n" + channel + "".join(spatial)
                    for channel in ("c", "k")
                    for spatial in itertools.permutations("hwxy", 2)]
        candidates = sorted({f"{left},{right}->nchw"
                             for left, right in itertools.product(operands, repeat=2)
                             if all((left + right).count(label) for label in "nchw")
                             and len(set(left + right) - set("nchw")) <= args.max_reduction_labels})
    print(f"equations={len(candidates)}", flush=True)
    hits = []
    tasks = ([int(value) for value in args.tasks.split(",")]
             if args.tasks else range(args.start, args.end + 1))
    for task in tasks:
        examples = load_examples(task)
        survivors = candidates[:]
        for index, example in enumerate(examples):
            inp, expected = encode(example["input"]), encode(example["output"])
            next_survivors = []
            for equation in survivors:
                try:
                    operands = (inp,) * args.arity
                    actual = np.einsum(equation, *operands, optimize=False)
                except (ValueError, MemoryError):
                    continue
                if actual.shape == expected.shape and np.array_equal(actual > 0, expected > 0):
                    next_survivors.append(equation)
            survivors = next_survivors
            if not survivors:
                break
        if survivors:
            row = {"task": task, "fixed_examples": len(examples), "equations": survivors}
            hits.append(row)
            print(json.dumps(row), flush=True)
    (ROOT / args.output).write_text(json.dumps(hits, indent=2) + "\n")
    print(f"hits={len(hits)} output={args.output}", flush=True)


if __name__ == "__main__":
    main()
