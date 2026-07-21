#!/usr/bin/env python3
"""GPU search for exact single-node depthwise Conv solvers.

Depthwise kernels cost only 10*k_h*k_w parameters and write directly to the
uncharged graph output.  Large receptive fields can therefore be cheaper than
multi-stage rule graphs when a task preserves color channels.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
import torch
import torch.nn.functional as F

from gpu_direct_conv_search import ROOT, baseline_costs, load_examples


def fit(inputs: torch.Tensor, expected: torch.Tensor, shape: tuple[int, int],
        dilation: tuple[int, int], steps: int, lr: float, seed: int
        ) -> tuple[np.ndarray, np.ndarray] | None:
    torch.manual_seed(seed)
    kh, kw = shape
    weight = torch.zeros((10, 1, kh, kw), device=inputs.device, requires_grad=True)
    bias = torch.full((10,), -0.75, device=inputs.device, requires_grad=True)
    with torch.no_grad():
        weight[:, 0, kh // 2, kw // 2] = 1.5
        weight.add_(0.002 * torch.randn_like(weight))
    optimizer = torch.optim.Adam((weight, bias), lr=lr)
    signed = expected.to(torch.float32).mul_(2).sub_(1)
    padding = (dilation[0] * (kh // 2), dilation[1] * (kw // 2))
    for step in range(steps + 1):
        logits = F.conv2d(inputs, weight, bias, padding=padding,
                          dilation=dilation, groups=10)
        if step % 25 == 0 and torch.equal(logits > 0, expected):
            return (weight.detach().cpu().numpy().astype(np.float32),
                    bias.detach().cpu().numpy().astype(np.float32))
        margins = signed * logits
        positive, negative = margins[expected], margins[~expected]
        hard = torch.topk(negative, min(262144, negative.numel()), largest=False).values
        loss = (F.relu(.25 - positive).square().mean()
                + F.relu(.25 - hard).square().mean()
                + .02 * F.relu(.05 - negative).square().mean())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
    return None


def export(path: Path, weight: np.ndarray, bias: np.ndarray,
           dilation: tuple[int, int]) -> None:
    kh, kw = weight.shape[2:]
    ph, pw = dilation[0] * (kh // 2), dilation[1] * (kw // 2)
    inp = helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])
    out = helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])
    node = helper.make_node(
        "Conv", ["input", "weight", "bias"], ["output"], group=10,
        pads=[ph, pw, ph, pw], dilations=list(dilation))
    graph = helper.make_graph(
        [node], "gpu_depthwise_conv", [inp], [out],
        [numpy_helper.from_array(weight, "weight"), numpy_helper.from_array(bias, "bias")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)], ir_version=10)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, path)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", type=Path, default=ROOT / "full_audit_v93_verified.csv")
    parser.add_argument("--output", type=Path, default=ROOT / "solvers_gpu_depthwise_v93")
    parser.add_argument("--top", type=int, default=200)
    parser.add_argument("--steps", type=int, default=300)
    parser.add_argument("--lr", type=float, default=.04)
    parser.add_argument("--seed", type=int, default=20260713)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device("cuda:0")
    costs = baseline_costs(args.audit)
    tasks = [t for t, _ in sorted(costs.items(), key=lambda item: -item[1])[:args.top]]
    architectures = [
        ((1, 1), (1, 1)), ((1, 3), (1, 1)), ((3, 1), (1, 1)),
        ((3, 3), (1, 1)), ((3, 3), (2, 2)), ((3, 3), (3, 3)),
        ((5, 5), (1, 1)), ((5, 5), (2, 2)),
        ((7, 7), (1, 1)), ((9, 9), (1, 1)), ((11, 11), (1, 1)),
        ((15, 15), (1, 1)), ((21, 21), (1, 1)), ((29, 29), (1, 1)),
    ]
    args.output.mkdir(parents=True, exist_ok=True)
    print(f"device={torch.cuda.get_device_name(device)} tasks={len(tasks)}", flush=True)
    improvements = []
    for task in tasks:
        inputs, expected = load_examples(task)
        inputs, expected = inputs.to(device), expected.to(device)
        print(f"task{task:03d} baseline={costs[task]} examples={len(inputs)}", flush=True)
        # A depthwise output channel cannot become positive if that input color
        # is absent everywhere in the corresponding example.
        present_in = inputs.bool().flatten(2).any(2)
        present_out = expected.flatten(2).any(2)
        if torch.any(present_out & ~present_in):
            print("  skip: output introduces a missing color channel", flush=True)
            del inputs, expected
            continue
        for shape, dilation in architectures:
            cost = 10 * shape[0] * shape[1] + 10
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
