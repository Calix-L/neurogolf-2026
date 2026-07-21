"""Build the direct, fast task222 INT64 OneHot candidate."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v217_pool" / "task222.onnx"
OUT = Path(__file__).resolve().parent / "task222_direct_fast_onehot.onnx"
REFERENCE_OUT = Path(__file__).resolve().parent / "task222_reordered_reference.onnx"


def remove_nodes_by_output(graph: onnx.GraphProto, outputs: set[str]) -> None:
    kept = [node for node in graph.node if outputs.isdisjoint(node.output)]
    del graph.node[:]
    graph.node.extend(kept)


def remove_initializer(graph: onnx.GraphProto, name: str) -> None:
    kept = [value for value in graph.initializer if value.name != name]
    del graph.initializer[:]
    graph.initializer.extend(kept)


def reorder_einsum(node: onnx.NodeProto, order: list[int]) -> None:
    equation = next(a for a in node.attribute if a.name == "equation")
    left, right = equation.s.decode().split("->")
    terms = left.split(",")
    inputs = list(node.input)
    del node.input[:]
    node.input.extend(inputs[index] for index in order)
    equation.s = (",".join(terms[index] for index in order) + "->" + right).encode()


def build() -> Path:
    model = onnx.load(SOURCE)
    graph = model.graph

    insert_at = next(i for i, node in enumerate(graph.node) if "selBb" in node.output)
    remove_nodes_by_output(graph, {"selBb", "selBf", "selBu"})
    graph.node.insert(
        insert_at,
        helper.make_node(
            "OneHot",
            ["Bidx", "onehot_depth10", "onehot_values_f16"],
            ["selBf"],
            axis=-1,
        ),
    )

    for node in graph.node:
        for index, name in enumerate(node.input):
            if name == "selBu":
                # [1,10] broadcasts directly against e0c [1,1,10].
                node.input[index] = "selBf"

        if node.op_type != "Einsum":
            continue
        equation = next(a for a in node.attribute if a.name == "equation")
        if equation.s.endswith(b"->nc") and len(node.input) == 6:
            # The algebra is unchanged.  Ordering each adjacent-pair group
            # together avoids ORT's very slow default contraction path.
            reorder_einsum(node, [5, 2, 3, 4, 0, 1])
        elif equation.s.endswith((b"->nh", b"->nw")) and "selBf_co" in node.input:
            # Keep the batch dimension on the direct [1,10] OneHot selector.
            equation.s = equation.s.replace(b",c,", b",nc,")
            reorder_einsum(node, [4, 6, 2, 3, 5, 0, 1])

    remove_initializer(graph, "iota10i")
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.array(10, np.int64), "onehot_depth10"),
            numpy_helper.from_array(
                np.array([0.0, 1.0], np.float16), "onehot_values_f16"
            ),
        ]
    )

    del graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    return OUT


def build_reordered_reference() -> Path:
    """Build a fast, semantically identical copy of the v217 baseline.

    Each Einsum input is moved together with its equation term, so this is
    only a serialization-level operand permutation.  It makes large fresh
    equivalence gates practical without changing any baseline computation.
    """
    model = onnx.load(SOURCE)
    for node in model.graph.node:
        if node.op_type != "Einsum":
            continue
        equation = next(a for a in node.attribute if a.name == "equation")
        if equation.s.endswith(b"->nc") and len(node.input) == 6:
            reorder_einsum(node, [5, 2, 3, 4, 0, 1])
        elif equation.s.endswith((b"->nh", b"->nw")) and len(node.input) == 7:
            reorder_einsum(node, [4, 6, 2, 3, 5, 0, 1])
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, REFERENCE_OUT)
    return REFERENCE_OUT


if __name__ == "__main__":
    print(build())
    print(build_reordered_reference())
