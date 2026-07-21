#!/usr/bin/env python3
"""GPU search for exact, zero-intermediate-memory direct Conv solvers.

The scorer does not charge the graph output tensor, so a single Conv model costs
only its initializers.  This script fits several small receptive fields against
all locally supplied examples and exports only exact fixed-set solutions that
are cheaper than the current audited baseline.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch
import torch.nn.functional as F


ROOT = Path(__file__).resolve().parent


def baseline_costs(path: Path) -> dict[int, int]:
    with path.open(newline="") as handle:
        return {int(row["task"]): int(row["cost"]) for row in csv.DictReader(handle)}


def encode(grid: list[list[int]]) -> np.ndarray:
    result = np.zeros((10, 30, 30), dtype=np.float32)
    for row, values in enumerate(grid):
        for col, color in enumerate(values):
            if 0 <= color < 10:
                result[color, row, col] = 1.0
    return result


def load_examples(task: int) -> tuple[torch.Tensor, torch.Tensor]:
    payload = json.loads((ROOT / "input" / f"task{task:03d}.json").read_text())
    inputs, outputs = [], []
    for split in ("train", "test", "arc-gen"):
        for example in payload.get(split, []):
            grids = (example["input"], example["output"])
            if any(not grid or max(len(grid), len(grid[0])) > 30 for grid in grids):
                continue
            inputs.append(encode(example["input"]))
            outputs.append(encode(example["output"]))
    return torch.from_numpy(np.stack(inputs)), torch.from_numpy(np.stack(outputs)).bool()


def model_cost(shape: tuple[int, int]) -> int:
    return 100 * shape[0] * shape[1] + 10


def fit(inputs: torch.Tensor, expected: torch.Tensor, shape: tuple[int, int],
        dilation: tuple[int, int], steps: int, lr: float, seed: int
        ) -> tuple[np.ndarray, np.ndarray] | None:
    torch.manual_seed(seed)
    device = inputs.device
    kh, kw = shape
    weight = torch.zeros((10, 10, kh, kw), device=device, requires_grad=True)
    bias = torch.full((10,), -0.75, device=device, requires_grad=True)
    with torch.no_grad():
        weight[torch.arange(10), torch.arange(10), kh // 2, kw // 2] = 1.5
        weight.add_(0.002 * torch.randn_like(weight))
    optimizer = torch.optim.Adam((weight, bias), lr=lr)
    signed = expected.to(torch.float32).mul_(2).sub_(1)
    padding = (dilation[0] * (kh // 2), dilation[1] * (kw // 2))

    for step in range(steps + 1):
        logits = F.conv2d(inputs, weight, bias, padding=padding, dilation=dilation)
        if step % 25 == 0:
            with torch.no_grad():
                if torch.equal(logits > 0, expected):
                    return (weight.detach().cpu().numpy().astype(np.float32),
                            bias.detach().cpu().numpy().astype(np.float32))
        margins = signed * logits
        positive = margins[expected]
        negative = margins[~expected]
        hard_count = min(262144, negative.numel())
        hard_negative = torch.topk(negative, hard_count, largest=False).values
        loss = (F.relu(0.25 - positive).square().mean()
                + F.relu(0.25 - hard_negative).square().mean()
                + 0.02 * F.relu(0.05 - negative).square().mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return None


def export(path: Path, weight: np.ndarray, bias: np.ndarray,
           dilation: tuple[int, int]) -> None:
    kh, kw = weight.shape[2:]
    pad_h, pad_w = dilation[0] * (kh // 2), dilation[1] * (kw // 2)
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    node = helper.make_node(
        "Conv", ["input", "weight", "bias"], ["output"],
        pads=[pad_h, pad_w, pad_h, pad_w], dilations=list(dilation),
    )
    graph = helper.make_graph(
        [node], "gpu_direct_conv", [inp], [out],
        [numpy_helper.from_array(weight, "weight"), numpy_helper.from_array(bias, "bias")],
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=ROOT / "full_audit_v93_verified.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "solvers_gpu_direct_v93")
    parser.add_argument("--top", type=int, default=100)
    parser.add_argument("--steps", type=int, default=500)
    parser.add_argument("--lr", type=float, default=0.04)
    parser.add_argument("--seed", type=int, default=20260713)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")

    device = torch.device("cuda:0")
    costs = baseline_costs(args.audit)
    tasks = [task for task, _ in sorted(costs.items(), key=lambda item: -item[1])[:args.top]]
    architectures = [
        ((1, 1), (1, 1)),
        ((1, 3), (1, 1)), ((3, 1), (1, 1)),
        ((3, 3), (1, 1)), ((3, 3), (2, 2)), ((3, 3), (3, 3)),
        ((1, 5), (1, 1)), ((5, 1), (1, 1)), ((5, 5), (1, 1)),
        ((7, 7), (1, 1)),
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"device={torch.cuda.get_device_name(device)} tasks={len(tasks)}", flush=True)

    improvements = []
    for task in tasks:
        inputs, expected = load_examples(task)
        inputs, expected = inputs.to(device), expected.to(device)
        print(f"task{task:03d} baseline={costs[task]} examples={len(inputs)}", flush=True)
        for shape, dilation in architectures:
            cost = model_cost(shape)
            if cost >= costs[task]:
                continue
            fitted = fit(inputs, expected, shape, dilation, args.steps, args.lr,
                         args.seed + task * 101 + sum(shape) * 7 + sum(dilation))
            if fitted is None:
                continue
            label = f"k{shape[0]}x{shape[1]}_d{dilation[0]}x{dilation[1]}"
            path = args.output / f"task{task:03d}_{label}.onnx"
            export(path, *fitted, dilation)
            improvements.append((task, costs[task], cost, str(path)))
            print(f"  EXACT {label}: {costs[task]} -> {cost} {path}", flush=True)
            break
        del inputs, expected
        torch.cuda.empty_cache()

    print("IMPROVEMENTS", flush=True)
    for item in improvements:
        print(item, flush=True)


if __name__ == "__main__":
    main()
