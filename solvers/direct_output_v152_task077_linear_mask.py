#!/usr/bin/env python3
"""Try a direct local Conv classifier for task077's hidden yellow pixels."""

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
TASK, COLOR, KERNEL = 77, 4, 11
RADIUS = KERNEL // 2


def make_design(rows):
    indices, indptr, targets = [], [0], []
    for item in rows:
        inp = np.asarray(item["input"], np.int8)
        out = np.asarray(item["output"], np.int8)
        height, width = inp.shape
        for row in range(30):
            for col in range(30):
                for ir in range(max(0, row - RADIUS), min(height, row + RADIUS + 1)):
                    kr = ir - row + RADIUS
                    for ic in range(max(0, col - RADIUS), min(width, col + RADIUS + 1)):
                        kc = ic - col + RADIUS
                        indices.append(int(inp[ir, ic]) * KERNEL * KERNEL + kr * KERNEL + kc)
                indptr.append(len(indices))
                targets.append(int(row < height and col < width and
                                   inp[row, col] != COLOR and out[row, col] == COLOR))
    matrix = csr_matrix(
        (np.ones(len(indices), np.float32), np.asarray(indices, np.int32),
         np.asarray(indptr, np.int64)),
        shape=(len(targets), 10 * KERNEL * KERNEL),
    )
    return matrix, np.asarray(targets, np.int8)


def build(coef, bias, output):
    nodes = [
        helper.make_node("Conv", ["input", "mask_w", "mask_b"], ["mask_score"],
                         name="mask_score", pads=[RADIUS] * 4),
        helper.make_node("Greater", ["mask_score", "zero"], ["hidden"], name="hidden"),
        helper.make_node("Where", ["hidden", "yellow", "input"], ["output"],
                         name="output"),
    ]
    inits = [
        numpy_helper.from_array(coef.reshape(1, 10, KERNEL, KERNEL).astype(np.float32),
                                name="mask_w"),
        numpy_helper.from_array(np.asarray([bias], np.float32), name="mask_b"),
        numpy_helper.from_array(np.asarray(0, np.float32), name="zero"),
        numpy_helper.from_array(np.eye(10, dtype=np.float32)[COLOR].reshape(1, 10, 1, 1),
                                name="yellow"),
    ]
    graph = helper.make_graph(
        nodes, "task077_direct_linear_mask",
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
    raw = json.loads((ROOT / "input/task077.json").read_text())
    rows = [x for split in ("train", "test", "arc-gen") for x in raw[split]]
    design, target = make_design(rows)
    print("design", design.shape, "nnz", design.nnz, "positive", int(target.sum()),
          flush=True)
    classifier = SGDClassifier(
        loss="hinge", alpha=1e-8, class_weight="balanced", fit_intercept=True,
        max_iter=400, tol=1e-8, shuffle=True, random_state=772026,
        average=True, n_jobs=-1,
    )
    classifier.fit(design, target)
    margin = design @ classifier.coef_[0] + classifier.intercept_[0]
    errors = int(np.count_nonzero((margin > 0) != target))
    print("train errors", errors, "min_pos", float(margin[target == 1].min()),
          "max_neg", float(margin[target == 0].max()), flush=True)
    output = HERE / "task077_direct_linear_mask.onnx"
    build(classifier.coef_[0], float(classifier.intercept_[0]), output)
    print(output)


if __name__ == "__main__":
    main()
