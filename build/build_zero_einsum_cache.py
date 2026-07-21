#!/usr/bin/env python3
"""Deduplicate repeated-input Einsum equations on diagnostic ARC relations."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from search_zero_einsum4_shortlist import enc, equations

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--extra", type=int, required=True)
    parser.add_argument("--allow-repeat", action="store_true")
    parser.add_argument("--exclude-file", action="append", default=[])
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    rng = np.random.default_rng(8487)
    dense = rng.integers(0, 10, size=(5, 7))
    sparse = np.zeros((7, 4), dtype=np.int64)
    mask = rng.random(sparse.shape) < 0.32
    sparse[mask] = rng.integers(1, 10, size=int(mask.sum()))
    affine = np.fromfunction(lambda i, j: (2 * i + 3 * j) % 10,
                             (6, 6), dtype=int).astype(np.int64)
    cross = np.zeros((6, 7), dtype=np.int64)
    cross[1, :] = np.arange(7) % 9 + 1
    cross[:, 3] = np.arange(6) % 9 + 1
    probes = [enc(g.tolist(), max(g.shape)) for g in
              (dense, sparse, affine, cross)]
    excluded = set()
    for exclude_file in args.exclude_file:
        for equation in json.loads((ROOT / exclude_file).read_text()):
            digest = hashlib.blake2b(digest_size=16)
            for x in probes:
                value = np.einsum(equation, x, x, x, x,
                                  optimize="greedy") > 0
                digest.update(np.packbits(value).tobytes())
            excluded.add(digest.digest())
    unique = {}
    source = equations(args.extra, args.allow_repeat)
    for equation in source:
        digest = hashlib.blake2b(digest_size=16)
        for x in probes:
            value = np.einsum(equation, x, x, x, x, optimize="greedy") > 0
            digest.update(np.packbits(value).tobytes())
        if digest.digest() not in excluded:
            unique.setdefault(digest.digest(), equation)
    output = sorted(unique.values())
    (ROOT / args.output).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps({"source": len(source), "unique": len(output),
                      "output": args.output}))


if __name__ == "__main__":
    main()
