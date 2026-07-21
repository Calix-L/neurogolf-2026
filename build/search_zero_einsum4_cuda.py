#!/usr/bin/env python3
"""CUDA evaluator for the large-side tail of repeated-input Einsum search."""
import argparse
import json
from pathlib import Path

import torch

from search_zero_einsum4_shortlist import enc, example_side

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", type=int, required=True)
    parser.add_argument("--equations-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--chunk", type=int, default=64)
    args = parser.parse_args()
    equations = json.loads((ROOT / args.equations_file).read_text())
    data = json.loads((ROOT / "input" / f"task{args.task:03d}.json").read_text())
    examples = sorted(sum((data.get(k, []) for k in
                           ("train", "test", "arc-gen")), []),
                      key=example_side)
    survivors = equations
    print("equations", len(equations), flush=True)
    for example in examples:
        s = example_side(example)
        x = torch.from_numpy(enc(example["input"], s)).cuda()
        y = torch.from_numpy(enc(example["output"], s) > 0).cuda()
        kept = []
        for start in range(0, len(survivors), args.chunk):
            block = survivors[start:start + args.chunk]
            flags = []
            for equation in block:
                try:
                    value = torch.einsum(equation, x, x, x, x)
                    flags.append(torch.all((value > 0) == y))
                except RuntimeError:
                    flags.append(torch.tensor(False, device="cuda"))
                    torch.cuda.empty_cache()
            matches = torch.stack(flags).cpu().numpy()
            kept.extend(eq for eq, ok in zip(block, matches) if ok)
        survivors = kept
        if not survivors:
            break
    result = {"task": args.task, "fixed_examples": len(examples),
              "equations": survivors}
    (ROOT / args.output).write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)


if __name__ == "__main__":
    main()
