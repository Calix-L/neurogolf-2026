#!/usr/bin/env python3
"""Generate a reusable gzip JSONL corpus for one ARC-GEN task."""

from __future__ import annotations

import argparse
import gzip
import importlib
import json
import multiprocessing as mp
import random
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parent


def worker(job):
    generator_id, seed, count, part = job
    sys.path.insert(0, str(ROOT / "external" / "ARC-GEN"))
    generator = importlib.import_module(f"tasks.task_{generator_id}")
    random.seed(seed)
    produced = attempts = 0
    temporary = part.with_suffix(part.suffix + ".tmp")
    with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as stream:
        while produced < count:
            attempts += 1
            if attempts > max(1000, count * 2):
                raise RuntimeError("too many invalid ARC-GEN draws")
            try:
                example = generator.generate()
            except (IndexError, TypeError, ValueError, ZeroDivisionError):
                continue
            grids = (example.get("input"), example.get("output"))
            if any(not grid or not grid[0] or len(grid) > 30 or len(grid[0]) > 30
                   for grid in grids):
                continue
            stream.write(json.dumps({"input": grids[0], "output": grids[1]},
                                    separators=(",", ":")) + "\n")
            produced += 1
    temporary.replace(part)
    return produced


def cached_count(path: Path) -> int | None:
    """Return the number of complete cached rows, or None for a broken shard."""
    if not path.exists():
        return None
    try:
        with gzip.open(path, "rt", encoding="utf-8") as stream:
            return sum(1 for line in stream if line.strip())
    except (EOFError, OSError):
        return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--generator", required=True)
    parser.add_argument("--samples", type=int, default=10000)
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", action="store_true",
                        help="Reuse complete shards and regenerate only incomplete ones")
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    sizes = [args.samples // args.workers] * args.workers
    for index in range(args.samples % args.workers):
        sizes[index] += 1
    parts = [args.output.with_suffix(args.output.suffix + f".part{index:02d}")
             for index in range(args.workers)]
    counts: list[int | None] = [None] * args.workers
    jobs, job_indices = [], []
    for index, (size, part) in enumerate(zip(sizes, parts)):
        count = cached_count(part) if args.resume else None
        if count == size:
            counts[index] = count
            continue
        jobs.append((args.generator, args.seed + index, size, part))
        job_indices.append(index)
    if jobs:
        with mp.get_context("spawn").Pool(min(args.workers, len(jobs))) as pool:
            for index, count in zip(job_indices, pool.map(worker, jobs)):
                counts[index] = count
    assert all(count is not None for count in counts)
    with args.output.open("wb") as output:
        for part in parts:
            output.write(part.read_bytes())  # concatenated gzip members are valid
            part.unlink()
    manifest = {
        "generator": args.generator,
        "samples": sum(int(count) for count in counts),
        "seed": args.seed,
        "workers": args.workers,
        "format": "concatenated-gzip-jsonl",
    }
    args.output.with_suffix(args.output.suffix + ".json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest))


if __name__ == "__main__":
    main()
