#!/usr/bin/env python3
"""Shrink task364's exact ternary raw-neighborhood hash to modulus 96."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task364_gap" / "task364_raw_hash_where.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_raw_hash_mod96.onnx"
MODULUS = 96
WEIGHTS = np.asarray([-48, 5, 8, 7, 24], dtype=np.int16)

OLD_A = np.asarray(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 1, 0, 0, 2, 4, 0, 2, 0, 4, 4, 4, 4, 4],
    dtype=np.uint8,
)
OLD_B = np.asarray(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 0, 0, 4, 0, 0, 2, 4, 0, 2, 0, 4, 1, 4, 4, 4],
    dtype=np.uint8,
)


def make_tables() -> tuple[np.ndarray, np.ndarray]:
    table_a = np.zeros(MODULUS, dtype=np.uint8)
    table_b = np.zeros(MODULUS, dtype=np.uint8)
    owners: dict[int, tuple[int, int]] = {}
    bit_weights = np.asarray([1, 2, 4, 8, 16], dtype=np.int16)
    score_min, score_max = 0, 0
    for raw in np.ndindex(*(3,) * 5):
        values = np.asarray(raw, dtype=np.int16)
        old_index = int((values == 1) @ bit_weights)
        pair = int(OLD_A[old_index]), int(OLD_B[old_index])
        score = int(values @ WEIGHTS)
        score_min, score_max = min(score_min, score), max(score_max, score)
        assert -MODULUS <= score < MODULUS
        index = score if score >= 0 else MODULUS + score
        if index in owners and owners[index] != pair:
            raise AssertionError((raw, index, owners[index], pair))
        owners[index] = pair
        table_a[index], table_b[index] = pair
    assert (score_min, score_max) == (-96, 88)
    return table_a, table_b


def replace(graph: onnx.GraphProto, name: str, value: np.ndarray) -> None:
    tensor = next(item for item in graph.initializer if item.name == name)
    tensor.CopyFrom(numpy_helper.from_array(value, name))


def build() -> Path:
    model = onnx.load(SOURCE)
    table_a, table_b = make_tables()
    weight = np.zeros((1, 1, 3, 3), dtype=np.int8)
    weight[0, 0, 0, 1] = WEIGHTS[0]
    weight[0, 0, 1, 2] = WEIGHTS[1]
    weight[0, 0, 2, 1] = WEIGHTS[2]
    weight[0, 0, 1, 0] = WEIGHTS[3]
    weight[0, 0, 1, 1] = WEIGHTS[4]
    replace(model.graph, "Wc", weight)
    replace(model.graph, "tabA", table_a)
    replace(model.graph, "tabB", table_b)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
