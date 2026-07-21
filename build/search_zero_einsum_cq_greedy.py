#!/usr/bin/env python3
"""Greedy synthesis of arbitrary-size repeated-input Einsum CQs."""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent
ATOMS = []


def side(e):
    return max(len(e["input"]), len(e["input"][0]),
               len(e["output"]), len(e["output"][0]))


def grid_relation(grid, s):
    value = np.zeros((10, s, s), dtype=bool)
    for r, row in enumerate(grid):
        for q, color in enumerate(row):
            value[color, r, q] = True
    return value


def signatures(example):
    s = side(example)
    relation = grid_relation(example["input"], s)
    target = grid_relation(example["output"], s)
    if any(atom[0] == "l" for atom in ATOMS):
        kk, ll, xx, yy = np.meshgrid(np.arange(10), np.arange(10),
                                     np.arange(s), np.arange(s), indexing="ij")
        variables = {"k": kk.ravel(), "l": ll.ravel(),
                     "x": xx.ravel(), "y": yy.ravel()}
        count = kk.size
    else:
        kk, xx, yy = np.meshgrid(np.arange(10), np.arange(s), np.arange(s),
                                 indexing="ij")
        variables = {"k": kk.ravel(), "x": xx.ravel(), "y": yy.ravel()}
        count = kk.size
    positives = []
    negatives = []
    for c in range(10):
        for h in range(s):
            for w in range(s):
                values = {"c": c, "h": h, "w": w, **variables}
                masks = np.zeros(count, dtype=np.uint64)
                for bit, (ac, ar, aq) in enumerate(ATOMS):
                    present = relation[values[ac], values[ar], values[aq]]
                    if np.ndim(present) == 0:
                        if present:
                            masks |= np.uint64(1) << np.uint64(bit)
                    else:
                        masks[present] |= np.uint64(1) << np.uint64(bit)
                unique = np.unique(masks)
                (positives if target[c, h, w] else negatives).append(unique)
    return positives, np.unique(np.concatenate(negatives))


def synthesize(example):
    positives, negatives = signatures(example)
    selected = np.uint64(0)
    all_bits = range(len(ATOMS))
    while True:
        surviving = negatives[(negatives & selected) == selected]
        if not len(surviving):
            break
        best = None
        for bit in all_bits:
            flag = np.uint64(1) << np.uint64(bit)
            if selected & flag:
                continue
            trial = selected | flag
            if any(not np.any((options & trial) == trial)
                   for options in positives):
                continue
            removed = len(surviving) - int(np.count_nonzero(
                (surviving & trial) == trial))
            labels = set(ATOMS[bit])
            missing_bonus = len(labels & (set("chw") - labels_in(selected)))
            score = (removed, missing_bonus)
            if best is None or score > best[0]:
                best = (score, flag)
        if best is None or best[0][0] == 0:
            return None
        selected |= best[1]
    # Einsum output labels must occur in at least one selected atom.
    for required in "chw":
        if required in labels_in(selected):
            continue
        choices = []
        for bit, atom in enumerate(ATOMS):
            flag = np.uint64(1) << np.uint64(bit)
            trial = selected | flag
            if required in atom and all(np.any((options & trial) == trial)
                                        for options in positives):
                choices.append(flag)
        if not choices:
            return None
        selected |= choices[0]
    return [ATOMS[bit] for bit in all_bits
            if selected & (np.uint64(1) << np.uint64(bit))]


def synthesize_beam(example, width=32, max_atoms=12):
    positives, negatives = signatures(example)
    states = [np.uint64(0)]
    seen = {0}
    for _ in range(max_atoms):
        expanded = []
        for selected in states:
            surviving = int(np.count_nonzero(
                (negatives & selected) == selected))
            if surviving == 0 and set("chw") <= labels_in(selected):
                return [ATOMS[bit] for bit in range(len(ATOMS))
                        if selected & (np.uint64(1) << np.uint64(bit))]
            for bit in range(len(ATOMS)):
                flag = np.uint64(1) << np.uint64(bit)
                if selected & flag:
                    continue
                trial = selected | flag
                key = int(trial)
                if key in seen or any(not np.any((options & trial) == trial)
                                      for options in positives):
                    continue
                seen.add(key)
                remaining = int(np.count_nonzero(
                    (negatives & trial) == trial))
                missing = len(set("chw") - labels_in(trial))
                expanded.append(((remaining, missing), trial))
        if not expanded:
            return None
        expanded.sort(key=lambda item: item[0])
        states = [item[1] for item in expanded[:width]]
    return None


def labels_in(selected):
    labels = set()
    for bit, atom in enumerate(ATOMS):
        if selected & (np.uint64(1) << np.uint64(bit)):
            labels.update(atom)
    return labels


def equation(atoms):
    return ",".join("n" + "".join(atom) for atom in atoms) + "->nchw"


def encode(grid, s):
    return grid_relation(grid, s)[None].astype(np.float32)


def verify(eq, examples):
    for example in examples:
        s = side(example)
        x, y = encode(example["input"], s), encode(example["output"], s)
        try:
            actual = np.einsum(eq, *([x] * len(eq.split("->")[0].split(","))),
                               optimize="greedy")
        except (MemoryError, ValueError):
            return False
        if not np.array_equal(actual > 0, y > 0):
            return False
    return True


def main():
    global ATOMS
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--two-channels", action="store_true")
    parser.add_argument("--beam", type=int, default=0)
    parser.add_argument("--output", default="zero_einsum_cq_greedy_results.json")
    args = parser.parse_args()
    channels = "ckl" if args.two_channels else "ck"
    ATOMS = [(ch, r, q) for ch in channels for r in "hwxy" for q in "hwxy"]
    hits = []
    for task in range(1, 401):
        data = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
        examples = [e for split in ("train", "test", "arc-gen")
                    for e in data.get(split, []) if side(e) <= 30]
        if not examples or min(map(side, examples)) > args.limit:
            continue
        if any(not set(sum(e["output"], [])) <= set(sum(e["input"], []))
               for e in examples):
            continue
        seed = min(examples, key=side)
        atoms = (synthesize_beam(seed, args.beam) if args.beam
                 else synthesize(seed))
        if atoms is None:
            continue
        eq = equation(atoms)
        first = verify(eq, [seed])
        fixed = first and verify(eq, examples)
        row = {"task": task, "atoms": len(atoms), "equation": eq,
               "first": first, "fixed": fixed}
        print(json.dumps(row), flush=True)
        if fixed:
            hits.append(row)
    (ROOT / args.output).write_text(
        json.dumps(hits, indent=2) + "\n")


if __name__ == "__main__":
    main()
