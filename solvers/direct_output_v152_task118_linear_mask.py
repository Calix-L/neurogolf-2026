#!/usr/bin/env python3
"""Fit a compact direct spatial classifier for task118's hidden cyan mask.

The output differs from the input only where cyan cross pixels were hidden as
gray.  A single translation-shared Conv classifies those pixels from a 13x13
one-hot neighbourhood; Greater creates a boolean mask and the final Where
writes the competition output directly.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from scipy.sparse import csr_matrix
from sklearn.linear_model import SGDClassifier


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
TASK = 118
KERNEL = 13
RADIUS = KERNEL // 2


def examples():
    data = json.loads((ROOT / "input" / f"task{TASK:03d}.json").read_text())
    return [item for split in ("train", "test", "arc-gen") for item in data[split]]


def make_design(rows):
    """Sparse one-hot patch matrix for all 30x30 output locations."""
    indices: list[int] = []
    indptr = [0]
    targets: list[int] = []
    for item in rows:
        inp = np.asarray(item["input"], dtype=np.int8)
        out = np.asarray(item["output"], dtype=np.int8)
        height, width = inp.shape
        for row in range(30):
            for col in range(30):
                for ir in range(max(0, row - RADIUS), min(height, row + RADIUS + 1)):
                    kr = ir - row + RADIUS
                    for ic in range(max(0, col - RADIUS), min(width, col + RADIUS + 1)):
                        kc = ic - col + RADIUS
                        indices.append(int(inp[ir, ic]) * KERNEL * KERNEL + kr * KERNEL + kc)
                indptr.append(len(indices))
                targets.append(int(row < height and col < width and inp[row, col] == 5
                                   and out[row, col] == 8))
    data = np.ones(len(indices), dtype=np.float32)
    matrix = csr_matrix(
        (data, np.asarray(indices, np.int32), np.asarray(indptr, np.int64)),
        shape=(len(targets), 10 * KERNEL * KERNEL),
    )
    return matrix, np.asarray(targets, np.int8)


def build(weights: np.ndarray, bias: float, output: Path):
    # scipy feature order is [color, kernel_row, kernel_col], exactly Conv W.
    weight = weights.reshape(1, 10, KERNEL, KERNEL).astype(np.float32)
    nodes = [
        helper.make_node(
            "Conv", ["input", "mask_w", "mask_b"], ["mask_score"],
            name="mask_score", pads=[RADIUS, RADIUS, RADIUS, RADIUS],
        ),
        helper.make_node("Greater", ["mask_score", "zero"], ["hidden_cyan"],
                         name="hidden_cyan"),
        helper.make_node("Where", ["hidden_cyan", "cyan", "input"], ["output"],
                         name="output"),
    ]
    inits = [
        numpy_helper.from_array(weight, name="mask_w"),
        numpy_helper.from_array(np.asarray([bias], np.float32), name="mask_b"),
        numpy_helper.from_array(np.asarray(0, np.float32), name="zero"),
        numpy_helper.from_array(
            np.eye(10, dtype=np.float32)[8].reshape(1, 10, 1, 1), name="cyan"
        ),
    ]
    graph = helper.make_graph(
        nodes,
        "task118_direct_linear_mask",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 10
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, output)


def main():
    rows = examples()
    design, target = make_design(rows)
    print("design", design.shape, "nnz", design.nnz, "positive", int(target.sum()),
          flush=True)
    # SGD is used here because the fixed corpus contains about 240k translated
    # pixel examples.  A near-hard-margin hinge fit is enough to decide whether
    # this operator family is structurally viable before exact stress gating.
    classifier = SGDClassifier(
        loss="hinge",
        alpha=1e-8,
        class_weight="balanced",
        fit_intercept=True,
        max_iter=300,
        tol=1e-7,
        shuffle=True,
        random_state=1182026,
        average=True,
        n_jobs=-1,
    )
    classifier.fit(design, target)
    margin = design @ classifier.coef_[0] + classifier.intercept_[0]
    prediction = margin > 0
    print(
        "train errors", int(np.count_nonzero(prediction != target)),
        "min_pos", float(margin[target == 1].min()),
        "max_neg", float(margin[target == 0].max()),
        flush=True,
    )
    output = HERE / "task118_direct_linear_mask.onnx"
    build(classifier.coef_[0], float(classifier.intercept_[0]), output)
    print(output)


if __name__ == "__main__":
    main()
