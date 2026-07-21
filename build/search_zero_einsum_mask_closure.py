#!/usr/bin/env python3
"""Find arbitrary-size repeated-input Einsum mask intersections.

For a retained input/transpose base, every other repeated-input operand is a
broadcast support feature.  A valid feature must be true on every target cell;
the intersection of all such features is therefore the smallest reachable
output.  This decides the whole powerset without enumerating it, then greedily
selects a compact equivalent subset.
"""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent


def encode(grid):
    out = np.zeros((1, 10, 30, 30), dtype=bool)
    a = np.asarray(grid, dtype=np.int64)
    rr, cc = np.indices(a.shape)
    out[0, a, rr, cc] = True
    return out


def templates():
    return ["n" + ch + ah + aw for ch in "ck" for ah in "hwi"
            for aw in "hwj"]


def feature(x, template):
    retained = "n" + "".join(c for c in "chw" if c in template)
    value = np.einsum(f"{template}->{retained}", x, optimize="greedy") > 0
    shape = [1, 1, 1, 1]
    for axis, char in enumerate("nchw"):
        if char in retained:
            shape[axis] = value.shape[retained.index(char)]
    return np.broadcast_to(value.reshape(shape), (1, 10, 30, 30))


def equation(base, selected):
    pool = iter(c for c in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ"
                if c not in "nchw")
    operands = [base]
    for template in selected:
        replace = {char: next(pool) for char in "kij" if char in template}
        operands.append("".join(replace.get(char, char) for char in template))
    return ",".join(operands) + "->nchw"


def solve(examples, base_name):
    encoded = [(encode(e["input"]), encode(e["output"])) for e in examples]
    bases = [(x if base_name == "nchw" else x.transpose(0, 1, 3, 2), y)
             for x, y in encoded]
    if any(np.any(y & ~base) for base, y in bases):
        return None
    ts = templates()
    caches = [{t: feature(x, t) for t in ts} for x, _ in encoded]
    admissible = [t for t in ts if all(not np.any(y & ~cache[t])
                                       for (_, y), cache in zip(bases, caches))]
    for (base, y), cache in zip(bases, caches):
        actual = base.copy()
        for t in admissible:
            actual &= cache[t]
        if not np.array_equal(actual, y):
            return None

    # Greedy set cover of the unwanted base cells; then prune redundancies.
    universe = {(i, int(p)) for i, (base, y) in enumerate(bases)
                for p in np.flatnonzero(base & ~y)}
    cover = {t: {(i, int(p)) for i, ((base, y), cache) in
                 enumerate(zip(bases, caches))
                 for p in np.flatnonzero((base & ~y) & ~cache[t])}
             for t in admissible}
    remaining = set(universe)
    selected = []
    while remaining:
        best = max(admissible, key=lambda t: len(cover[t] & remaining))
        gained = cover[best] & remaining
        if not gained:
            return None
        selected.append(best)
        remaining -= gained
    for t in selected[::-1]:
        trial = [q for q in selected if q != t]
        if set().union(*(cover[q] for q in trial)) >= universe:
            selected = trial
    return selected


def main():
    hits = []
    for task in range(1, 401):
        data = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
        examples = [e for split in ("train", "test", "arc-gen")
                    for e in data.get(split, [])
                    if max(len(e["input"]), len(e["input"][0]),
                           len(e["output"]), len(e["output"][0])) <= 30]
        for base in ("nchw", "ncwh"):
            selected = solve(examples, base)
            if selected is not None:
                row = {"task": task, "base": base, "masks": selected,
                       "equation": equation(base, selected),
                       "fixed_examples": len(examples)}
                hits.append(row)
                print(json.dumps(row), flush=True)
    (ROOT / "zero_einsum_mask_closure_results.json").write_text(
        json.dumps(hits, indent=2) + "\n")


if __name__ == "__main__":
    main()
