"""Pack task364's five-bit local topology lookup into 24 signed indices."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v220_pool" / "task364.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_mod24_lookup.onnx"


OLD_A = np.asarray(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 1, 0, 0, 2, 4, 0, 2, 0, 4, 4, 4, 4, 4],
    dtype=np.uint8,
)
OLD_B = np.asarray(
    [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
     0, 0, 0, 4, 0, 0, 2, 4, 0, 2, 0, 4, 1, 4, 4, 4],
    dtype=np.uint8,
)


def packed_tables() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Bit order is up, right, down, left, center.  Scores are in [-15,12].
    coefficients = np.asarray([-6, -9, 7, 4, 1], dtype=np.int16)
    table_a = np.zeros(24, dtype=np.uint8)
    table_b = np.zeros(24, dtype=np.uint8)
    owners: dict[int, tuple[int, int]] = {}
    for pattern in range(32):
        bits = np.asarray([(pattern >> bit) & 1 for bit in range(5)], np.int16)
        score = int(bits @ coefficients)
        assert -24 <= score < 24
        packed_index = score if score >= 0 else 24 + score
        value = int(OLD_A[pattern]), int(OLD_B[pattern])
        if packed_index in owners and owners[packed_index] != value:
            raise AssertionError((pattern, packed_index, owners[packed_index], value))
        owners[packed_index] = value
        table_a[packed_index], table_b[packed_index] = value

    weight = np.zeros((1, 1, 3, 3), dtype=np.int8)
    weight[0, 0, 0, 1] = coefficients[0]  # up
    weight[0, 0, 1, 2] = coefficients[1]  # right
    weight[0, 0, 2, 1] = coefficients[2]  # down
    weight[0, 0, 1, 0] = coefficients[3]  # left
    weight[0, 0, 1, 1] = coefficients[4]  # center
    return weight, table_a, table_b


def replace_initializer(graph: onnx.GraphProto, name: str, value: np.ndarray) -> None:
    old = next(item for item in graph.initializer if item.name == name)
    old.CopyFrom(numpy_helper.from_array(value, name))


def build() -> Path:
    model = onnx.load(SOURCE)
    weight, table_a, table_b = packed_tables()
    replace_initializer(model.graph, "Wc", weight)
    replace_initializer(model.graph, "tabA", table_a)
    replace_initializer(model.graph, "tabB", table_b)
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
