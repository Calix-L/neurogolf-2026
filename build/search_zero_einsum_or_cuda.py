#!/usr/bin/env python3
"""Find outputs that are unions of zero-parameter repeated-input Einsums.

Every selected Einsum must be a subset of the expected one-hot output on every
fixed example.  If their union covers every expected cell, the expression can
be represented by parallel Einsum nodes followed by Max nodes, still at cost 0.
"""
import argparse
import json
from pathlib import Path

import numpy as np
import torch

from search_zero_einsum4_shortlist import enc, example_side

ROOT = Path(__file__).resolve().parent


def evaluate(equation, example):
    side = example_side(example)
    x = torch.from_numpy(enc(example["input"], side)).cuda()
    y = torch.from_numpy(enc(example["output"], side) > 0).cuda()
    try:
        z = torch.einsum(equation, x, x, x, x) > 0
    except RuntimeError:
        return None, y
    return z, y


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--equations-file", default="zero_e4r3_equations_dedup.json")
    p.add_argument("--tasks", nargs="*", type=int)
    p.add_argument("--output", default="zero_einsum_or_results.json")
    args = p.parse_args()
    equations = json.loads((ROOT / args.equations_file).read_text())
    tasks = args.tasks
    if not tasks:
        tasks = sorted(int(p.stem[4:]) for p in (ROOT / "zero_scan_e4r3_all").glob("task*.json"))

    results = []
    for pos, task in enumerate(tasks, 1):
        data = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
        examples = sorted(sum((data.get(k, []) for k in ("train", "test", "arc-gen")), []),
                          key=example_side)

        # The smallest example cheaply removes equations that produce any
        # false-positive cell, then all remaining examples establish safety.
        safe = []
        first = examples[0]
        for equation in equations:
            z, y = evaluate(equation, first)
            if z is not None and torch.any(z) and not torch.any(z & ~y):
                safe.append(equation)

        for example in examples[1:]:
            kept = []
            for equation in safe:
                z, y = evaluate(equation, example)
                if z is not None and not torch.any(z & ~y):
                    kept.append(equation)
            safe = kept
            if not safe:
                break

        # Greedy cover over all examples.  Exact set-cover optimality is not
        # needed to detect existence; union of every safe mask is decisive.
        masks = []
        targets = []
        for example in examples:
            side = example_side(example)
            targets.append(enc(example["output"], side).astype(bool).ravel())
        for equation in safe:
            parts = []
            for example in examples:
                z, _ = evaluate(equation, example)
                parts.append(z.cpu().numpy().ravel() if z is not None else np.zeros(0, bool))
            masks.append(np.concatenate(parts))
        target = np.concatenate(targets)
        union = np.logical_or.reduce(masks) if masks else np.zeros_like(target)
        cover = []
        uncovered = target.copy()
        remaining = list(range(len(safe)))
        while np.any(uncovered) and remaining:
            best = max(remaining, key=lambda i: int(np.count_nonzero(masks[i] & uncovered)))
            gain = int(np.count_nonzero(masks[best] & uncovered))
            if not gain:
                break
            cover.append(safe[best])
            uncovered &= ~masks[best]
            remaining.remove(best)
        if np.array_equal(union, target):
            results.append({"task": task, "safe": len(safe), "cover": cover})
        print(f"{pos}/{len(tasks)} task{task:03d} safe={len(safe)} "
              f"covered={int(np.count_nonzero(target & union))}/{int(np.count_nonzero(target))} "
              f"hit={np.array_equal(union, target)}", flush=True)
        (ROOT / args.output).write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
