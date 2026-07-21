#!/usr/bin/env python3
"""Build task364 with a ternary Fu hash and a fused final Where."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v222_pool" / "task364.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_raw_hash_where.onnx"
MODULUS = 104
WEIGHTS = np.asarray([-52, 7, 11, 5, 26], dtype=np.int16)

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
    for raw in np.ndindex(*(3,) * 5):
        raw_array = np.asarray(raw, dtype=np.int16)
        bits = raw_array == 1
        old_index = int(bits @ np.asarray([1, 2, 4, 8, 16]))
        value = int(OLD_A[old_index]), int(OLD_B[old_index])
        score = int(raw_array @ WEIGHTS)
        assert -MODULUS <= score < MODULUS
        index = score if score >= 0 else MODULUS + score
        if index in owners and owners[index] != value:
            raise AssertionError((raw, index, owners[index], value))
        owners[index] = value
        table_a[index], table_b[index] = value
    return table_a, table_b


def replace_initializer(graph: onnx.GraphProto, name: str, value: np.ndarray) -> None:
    item = next(initializer for initializer in graph.initializer if initializer.name == name)
    item.CopyFrom(numpy_helper.from_array(value, name))


def build() -> Path:
    model = onnx.load(SOURCE)
    graph = model.graph
    table_a, table_b = make_tables()

    weight = np.zeros((1, 1, 3, 3), dtype=np.int8)
    weight[0, 0, 0, 1] = WEIGHTS[0]
    weight[0, 0, 1, 2] = WEIGHTS[1]
    weight[0, 0, 2, 1] = WEIGHTS[2]
    weight[0, 0, 1, 0] = WEIGHTS[3]
    weight[0, 0, 1, 1] = WEIGHTS[4]
    replace_initializer(graph, "Wc", weight)
    replace_initializer(graph, "tabA", table_a)
    replace_initializer(graph, "tabB", table_b)
    replace_initializer(
        graph,
        "K",
        np.asarray([2, 4, 16, 99, 99, 99, 8, 99, 99, 99], dtype=np.uint8).reshape(10, 1, 1),
    )

    del graph.initializer[[item.name for item in graph.initializer].index("twou")]
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray(1, dtype=np.uint8), "one"),
            numpy_helper.from_array(np.asarray(0, dtype=np.uint8), "zero"),
        ]
    )

    rebuilt: list[onnx.NodeProto] = []
    for node in graph.node:
        if node.op_type == "Mod" and list(node.output) == ["Gu"]:
            rebuilt.append(helper.make_node("Equal", ["Fu", "one"], ["Gb"]))
        elif node.op_type == "ConvInteger" and node.input[0] == "Gu":
            copied = onnx.NodeProto()
            copied.CopyFrom(node)
            copied.input[0] = "Fu"
            rebuilt.append(copied)
        elif node.op_type == "Mul" and node.input[1] == "Gu" and node.output[0] != "SE5":
            rebuilt.append(helper.make_node("Where", ["Gb", node.input[0], "zero"], node.output))
        elif node.op_type == "Mul" and list(node.output) == ["SE5"]:
            rebuilt.append(helper.make_node("Where", ["Gb", node.input[0], "Fu"], ["v1"]))
        elif node.op_type == "Add" and list(node.output) == ["v1"]:
            continue
        else:
            copied = onnx.NodeProto()
            copied.CopyFrom(node)
            rebuilt.append(copied)

    del graph.node[:]
    graph.node.extend(rebuilt)
    del graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
