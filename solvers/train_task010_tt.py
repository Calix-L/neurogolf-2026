"""Fit an exact low-rank tensor train for all 3,024 legal task010 inputs."""

from __future__ import annotations

import argparse
import itertools
from pathlib import Path

import numpy as np
import torch


ROOT = Path(__file__).resolve().parents[1]


def dataset(device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    heights = np.array(list(itertools.permutations(range(1, 10), 4)), dtype=np.int64)
    target = np.full((len(heights), 10, 9, 9), -1.0, dtype=np.float32)
    for b, hs in enumerate(heights):
        target[b, 0, :, :] = 1.0
        for j, height in enumerate(hs):
            col = 2 * j + 1
            rank = 1 + int(np.sum(hs > height))
            target[b, 0, 9 - height :, col] = -1.0
            target[b, rank, 9 - height :, col] = 1.0
    return torch.from_numpy(heights - 1).to(device), torch.from_numpy(target).to(device)


class TensorTrain(torch.nn.Module):
    def __init__(self, ranks: list[int]):
        super().__init__()
        dims = [9, 9, 9, 9, 10, 9, 9]
        rr = [1, *ranks, 1]
        self.cores = torch.nn.ParameterList()
        for i, dim in enumerate(dims):
            scale = 1.0 / np.sqrt(max(1, rr[i] * dim))
            self.cores.append(torch.nn.Parameter(torch.randn(rr[i], dim, rr[i + 1]) * scale))

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        state = self.cores[0][0, h[:, 0], :]
        for j in range(1, 4):
            core = self.cores[j].permute(1, 0, 2)[h[:, j]]
            state = torch.einsum("bi,bij->bj", state, core)
        state = torch.einsum("bi,icj->bcj", state, self.cores[4])
        state = torch.einsum("bci,irj->bcrj", state, self.cores[5])
        return torch.einsum("bcri,iwj->bcrw", state, self.cores[6])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--ranks", default="2,3,3,3,3,2")
    parser.add_argument("--steps", type=int, default=20000)
    parser.add_argument("--batch", type=int, default=384)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--out", default="solvers_task010_tt/cores.npz")
    args = parser.parse_args()
    ranks = [int(x) for x in args.ranks.split(",")]
    if len(ranks) != 6:
        raise SystemExit("--ranks needs six comma-separated TT ranks")

    torch.manual_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    h, target = dataset(device)
    model = TensorTrain(ranks).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1000)
    best_wrong = target.numel()
    best = None

    for step in range(1, args.steps + 1):
        idx = torch.randint(len(h), (args.batch,), generator=generator, device=device)
        score = model(h[idx])
        signed = target[idx] * score
        loss = torch.relu(1.0 - signed).square().mean()
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
        optimizer.step()

        if step % 100 == 0 or step == args.steps:
            with torch.no_grad():
                wrong = 0
                margin = float("inf")
                for start in range(0, len(h), 256):
                    signed_full = target[start : start + 256] * model(h[start : start + 256])
                    wrong += int((signed_full <= 0).sum().item())
                    margin = min(margin, float(signed_full.min().item()))
                if wrong < best_wrong:
                    best_wrong = wrong
                    best = [x.detach().cpu().numpy().copy() for x in model.cores]
                if step % 500 == 0 or wrong == 0:
                    print(f"step={step} loss={loss.item():.8f} wrong={wrong} margin={margin:.6g}", flush=True)
                if wrong == 0 and margin > 0.05:
                    break

    if best is None:
        best = [x.detach().cpu().numpy() for x in model.cores]
    out = ROOT / args.out
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, *best, ranks=np.array(ranks), wrong=np.array(best_wrong))
    params = sum(x.size for x in best)
    print(f"saved {out}; ranks={ranks}; dense_core_params={params}; best_wrong={best_wrong}")


if __name__ == "__main__":
    main()
