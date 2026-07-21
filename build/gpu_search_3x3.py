"""GPU-screen high-cost tasks for exact local 3x3 Conv-ReLU-Conv solvers."""

from __future__ import annotations

from pathlib import Path

import torch

from sgd_1x1 import load_task
from sgd_train import export_onnx, train_sign_pattern
from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
BASELINE = ROOT / "tmp_v30"
OUTPUT = ROOT / "solvers_gpu_3x3"
MIN_USEFUL_BASELINE_COST = 7300


def main() -> None:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    OUTPUT.mkdir(exist_ok=True)
    device = torch.device("cuda:0")
    print(f"device={torch.cuda.get_device_name(device)}")
    exact = []

    for task in range(1, 401):
        baseline_cost = fast_cost((BASELINE / f"task{task:03d}.onnx").read_bytes())
        if baseline_cost <= MIN_USEFUL_BASELINE_COST:
            continue
        inputs, expected = load_task(task)
        if inputs is None:
            continue
        inputs = inputs.to(device)
        expected = expected.to(device)
        print(f"task{task:03d} baseline_fast={baseline_cost} examples={len(inputs)}", flush=True)

        for hidden in (1, 2, 4):
            first, second = train_sign_pattern(
                inputs, expected, max_steps=1000, hidden_channels=hidden
            )
            if first is None:
                continue
            candidate = OUTPUT / f"task{task:03d}_h{hidden}.onnx"
            export_onnx(first, second, candidate)
            exact.append((task, hidden, baseline_cost, str(candidate)))
            print(f"  exact h={hidden} path={candidate}", flush=True)
            break

    print("exact candidates:")
    for item in exact:
        print(item)


if __name__ == "__main__":
    main()
