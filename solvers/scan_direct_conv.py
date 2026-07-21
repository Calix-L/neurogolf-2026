#!/usr/bin/env python3
"""GPU probe for tasks solvable by one final dense Conv.

The competition does not charge the graph output, so an exact one-node Conv
costs only its kernel and bias parameters.  This scanner quickly rejects tasks
that are not translation-equivariantly linearly separable and saves exact
weights for the rare high-value hits.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parents[1]


def encode(task: int) -> tuple[torch.Tensor, torch.Tensor]:
    data = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
    examples = [item for split in ("train", "test", "arc-gen") for item in data.get(split, [])]
    x = torch.zeros((len(examples), 10, 30, 30), dtype=torch.float32)
    y = torch.zeros_like(x, dtype=torch.bool)
    for index, example in enumerate(examples):
        for r, row in enumerate(example["input"]):
            for c, color in enumerate(row):
                x[index, color, r, c] = 1
        for r, row in enumerate(example["output"]):
            for c, color in enumerate(row):
                y[index, color, r, c] = True
    return x, y


def fit(task: int, kernel: int, epochs: int, lr: float, seed: int) -> dict:
    torch.manual_seed(seed + task * 100 + kernel)
    device = torch.device("cuda")
    x, y = (value.to(device) for value in encode(task))
    weight = torch.nn.Parameter(torch.empty((10, 10, kernel, kernel), device=device))
    bias = torch.nn.Parameter(torch.full((10,), -0.5, device=device))
    torch.nn.init.normal_(weight, std=0.01)
    optimizer = torch.optim.Adam([weight, bias], lr=lr)
    signed = y.mul(2).sub(1)
    for epoch in range(1, epochs + 1):
        optimizer.zero_grad(set_to_none=True)
        logits = F.conv2d(x, weight, bias, padding=kernel // 2)
        hinge = F.relu(1 - signed * logits)
        loss = hinge[y].mean() + hinge[~y].mean()
        loss.backward()
        optimizer.step()
        if epoch % 50 == 0 or epoch == epochs:
            with torch.no_grad():
                wrong = int(((logits > 0) != y).sum())
                if wrong == 0:
                    break
    with torch.no_grad():
        logits = F.conv2d(x, weight, bias, padding=kernel // 2)
        prediction = logits > 0
        false_positive = int((prediction & ~y).sum())
        false_negative = int((~prediction & y).sum())
        positive_margin = float(logits[y].min())
        negative_margin = float((-logits[~y]).min())
    result = {
        "task": task,
        "kernel": kernel,
        "epochs": epoch,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "positive_margin": positive_margin,
        "negative_margin": negative_margin,
        "dense_cost": 100 * kernel * kernel + 10,
    }
    if false_positive + false_negative == 0:
        out = ROOT / f"solvers_task{task:03d}_direct_conv_k{kernel}.pt"
        torch.save({"weight": weight.cpu(), "bias": bias.cpu(), **result}, out)
        result["artifact"] = str(out.relative_to(ROOT))
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--tasks", required=True, help="comma-separated task numbers")
    parser.add_argument("--kernels", default="1,3,5")
    parser.add_argument("--epochs", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument("--output", type=Path, default=ROOT / "direct_conv_scan.json")
    args = parser.parse_args()
    tasks = [int(value) for value in args.tasks.split(",")]
    kernels = [int(value) for value in args.kernels.split(",")]
    results = []
    for task in tasks:
        for kernel in kernels:
            result = fit(task, kernel, args.epochs, args.lr, args.seed)
            results.append(result)
            print(json.dumps(result), flush=True)
            if result["false_positive"] + result["false_negative"] == 0:
                break
    args.output.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
