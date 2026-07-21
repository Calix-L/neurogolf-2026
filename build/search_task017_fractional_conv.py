#!/usr/bin/env python3
"""Search tiny depthwise Conv models for fractional task017 accuracy.

The Kaggle task score is multiplied by the fraction of whole held-out examples
that are exactly correct.  A deliberately partial solver can therefore beat a
larger exact graph.  This script fits one thresholded depthwise Conv (the Conv
is the graph output, so its 30x30 output is not charged as intermediate
memory), and ranks candidates by exact-example accuracy.
"""

from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.svm import LinearSVC


ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "external" / "ARC-GEN"))
from tasks import task_0dfd9992 as taskgen  # noqa: E402


@dataclass
class Batch:
    x: np.ndarray
    y: np.ndarray
    length: np.ndarray


def encode(grid: list[list[int]]) -> np.ndarray:
    out = np.zeros((10, 30, 30), dtype=np.uint8)
    for row, values in enumerate(grid):
        for col, value in enumerate(values):
            out[value, row, col] = 1
    return out


def examples(count: int, seed: int) -> Batch:
    rng = random.Random(seed)
    xs, ys, lengths = [], [], []
    for _ in range(count):
        mod = rng.randint(4, 9)
        length = rng.randint(4, mod)
        offset = rng.randint(1, length)
        wides = [rng.randint(2, 5) for _ in range(5)]
        talls = [rng.randint(2, 5) for _ in range(5)]
        rows = [rng.randint(0, 21 - tall) for tall in talls]
        cols = [rng.randint(0, 21 - wide) for wide in wides]
        item = taskgen.generate(
            mod=mod, length=length, offset=offset, rows=rows, cols=cols,
            wides=wides, talls=talls,
        )
        xs.append(encode(item["input"]))
        ys.append(encode(item["output"]))
        lengths.append(length)
    return Batch(np.stack(xs), np.stack(ys), np.asarray(lengths))


def codes_for(
    x: np.ndarray, kh: int, kw: int, dilation: int, pad_top: int, pad_left: int,
) -> np.ndarray:
    """Return a binary-patch code for each channel/output position."""
    n = x.shape[0]
    out = np.zeros((n, 10, 30, 30), dtype=np.uint16)
    bit = 0
    for kr in range(kh):
        for kc in range(kw):
            dr = kr * dilation - pad_top
            dc = kc * dilation - pad_left
            r0, r1 = max(0, -dr), min(30, 30 - dr)
            c0, c1 = max(0, -dc), min(30, 30 - dc)
            if r1 > r0 and c1 > c0:
                out[:, :, r0:r1, c0:c1] |= (
                    x[:, :, r0 + dr:r1 + dr, c0 + dc:c1 + dc].astype(np.uint16)
                    << bit
                )
            bit += 1
    return out


def fit_weights(codes: np.ndarray, truth: np.ndarray, taps: int, c_value: float):
    bit_features = ((np.arange(1 << taps)[:, None] >> np.arange(taps)) & 1).astype(np.float32)
    weights = np.zeros((10, taps), dtype=np.float32)
    biases = np.zeros(10, dtype=np.float32)
    for channel in range(10):
        code = codes[:, channel].ravel()
        label = truth[:, channel].ravel().astype(np.uint8)
        positive = np.bincount(code[label == 1], minlength=1 << taps)
        negative = np.bincount(code[label == 0], minlength=1 << taps)
        present = (positive + negative) > 0
        # Two weighted records per observed code preserve the contradictory
        # feature labels instead of collapsing them to a majority label.
        xx = np.concatenate((bit_features[present], bit_features[present]))
        yy = np.concatenate((np.ones(present.sum()), np.zeros(present.sum())))
        sw = np.concatenate((positive[present], negative[present])).astype(np.float64)
        keep = sw > 0
        observed = np.unique(yy[keep])
        if len(observed) == 1:
            biases[channel] = 1.0 if observed[0] else -1.0
            continue
        # Equalize the total positive/negative influence.  Whole-example
        # accuracy is intolerant of both false negatives and false positives;
        # raw cells are about 9:1 negative for each one-hot channel.
        for label in (0.0, 1.0):
            mask = (yy == label) & keep
            sw[mask] /= sw[mask].sum()
        clf = LinearSVC(
            C=c_value, dual="auto", max_iter=20000,
            tol=1e-7,
        )
        clf.fit(xx[keep], yy[keep], sample_weight=sw[keep])
        weights[channel] = clf.coef_[0]
        biases[channel] = clf.intercept_[0]
    return weights, biases


def evaluate(codes: np.ndarray, truth: np.ndarray, weights: np.ndarray, biases: np.ndarray):
    taps = weights.shape[1]
    bits = ((codes[..., None] >> np.arange(taps)) & 1).astype(np.float32)
    logits = np.einsum("ncpk,ck->ncp", bits.reshape(*bits.shape[:2], 900, taps), weights)
    logits += biases[None, :, None]
    predicted = logits.reshape(codes.shape) > 0
    return np.all(predicted == truth, axis=(1, 2, 3))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=1200)
    parser.add_argument("--valid", type=int, default=1200)
    parser.add_argument("--top", type=int, default=30)
    args = parser.parse_args()
    train = examples(args.train, 1701701)
    valid = examples(args.valid, 1701702)
    results = []
    for taps in range(4, 10):
        for kh, kw in ((1, taps), (taps, 1)):
            for dilation in range(1, 6):
                total_h = dilation * (kh - 1)
                total_w = dilation * (kw - 1)
                for pad_top in range(total_h + 1):
                    for pad_left in range(total_w + 1):
                        train_codes = codes_for(train.x, kh, kw, dilation, pad_top, pad_left)
                        valid_codes = codes_for(valid.x, kh, kw, dilation, pad_top, pad_left)
                        for c_value in (0.03, 0.3, 3.0, 30.0):
                            weights, biases = fit_weights(train_codes, train.y, taps, c_value)
                            exact = evaluate(valid_codes, valid.y, weights, biases)
                            accuracy = float(exact.mean())
                            cost = 10 * taps + 10
                            expected = (25.0 - math.log(cost)) * accuracy
                            by_length = {
                                int(length): float(exact[valid.length == length].mean())
                                for length in np.unique(valid.length)
                            }
                            row = (expected, accuracy, cost, kh, kw, dilation,
                                   pad_top, pad_left, c_value, by_length, weights, biases)
                            results.append(row)
                            results.sort(key=lambda item: item[0], reverse=True)
                            del results[args.top:]
                print("done", taps, kh, kw, dilation, "best", results[0][:10], flush=True)
    print("\nTOP")
    for index, row in enumerate(results):
        print(index, row[:10])
    np.savez_compressed(
        ROOT / "task017_fractional_conv_search.npz",
        rows=np.asarray([r[:9] for r in results], dtype=object),
        lengths=np.asarray([r[9] for r in results], dtype=object),
        weights=np.stack([r[10] for r in results]),
        biases=np.stack([r[11] for r in results]),
    )


if __name__ == "__main__":
    main()
