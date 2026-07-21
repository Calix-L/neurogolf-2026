"""GPU-screen high-cost tasks for exact pointwise Conv-ReLU-Conv solvers."""

from __future__ import annotations

from pathlib import Path

import torch

from local_scorer import score_onnx
from sgd_1x1 import export_1x1, load_task, train_optimized
from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "tmp_v30"
OUTPUT = ROOT / "solvers_gpu_1x1"
MIN_USEFUL_BASELINE_COST = 7200


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    OUTPUT.mkdir(exist_ok=True)
    device = torch.device("cuda:0")
    print(f"device={torch.cuda.get_device_name(device)}")
    improvements = []

    for task in range(1, 401):
        baseline_path = BASELINE / f"task{task:03d}.onnx"
        baseline_cost = fast_cost(baseline_path.read_bytes())
        if baseline_cost <= MIN_USEFUL_BASELINE_COST:
            continue
        inputs, expected = load_task(task)
        if inputs is None:
            continue
        inputs = inputs.to(device)
        expected = expected.to(device)
        print(f"task{task:03d} baseline={baseline_cost} examples={len(inputs)}", flush=True)

        for hidden in (1, 2, 4):
            first, second = train_optimized(
                inputs, expected, max_steps=300, hidden=hidden, device=str(device)
            )
            if first is None:
                continue
            candidate = OUTPUT / f"task{task:03d}_h{hidden}.onnx"
            export_1x1(first, second, candidate)
            scored = score_onnx(
                str(candidate), inputs[0].detach().cpu().numpy().reshape(1, 10, 30, 30)
            )
            cost = scored.get("cost")
            print(f"  exact h={hidden} status={scored['status']} cost={cost}", flush=True)
            if scored["status"] == "ok" and cost < baseline_cost:
                improvements.append((task, hidden, baseline_cost, cost, str(candidate)))
            break

    print("improvements:")
    for item in improvements:
        print(item)


if __name__ == "__main__":
    main()
