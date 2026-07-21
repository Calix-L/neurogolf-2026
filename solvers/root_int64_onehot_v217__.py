"""Replace range-Equal selector chains with exact INT64 OneHot nodes."""
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v217_pool"
OUT = Path(__file__).resolve().parent


def remove_nodes(graph, outputs: set[str]) -> None:
    kept = [node for node in graph.node if not any(name in outputs for name in node.output)]
    del graph.node[:]
    graph.node.extend(kept)


def remove_initializer(graph, name: str) -> None:
    graph.initializer.remove(next(value for value in graph.initializer if value.name == name))


def remove_value_info(graph, names: set[str]) -> None:
    kept = [value for value in graph.value_info if value.name not in names]
    del graph.value_info[:]
    graph.value_info.extend(kept)


def build115() -> None:
    model = onnx.load(SOURCE / "task115.onnx")
    graph = model.graph
    equal_index = next(i for i, n in enumerate(graph.node) if "seq_b" in n.output)
    remove_nodes(graph, {"seq_b", "seq_u8"})
    graph.node.insert(
        equal_index,
        helper.make_node(
            "OneHot", ["color_indices", "depth9", "onehot_values_u8"],
            ["seq_u8"], axis=1,
        ),
    )
    remove_initializer(graph, "color_range_1x9x1")
    graph.initializer.append(
        numpy_helper.from_array(np.array([0, 1], np.uint8), "onehot_values_u8")
    )
    remove_value_info(graph, {"seq_b", "seq_u8"})
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / "task115.onnx")


def build205() -> None:
    model = onnx.load(SOURCE / "task205.onnx")
    graph = model.graph
    insert_at = next(i for i, n in enumerate(graph.node) if "bEq" in n.output)
    remove_nodes(graph, {"bEq", "bF"})
    graph.node.insert(
        insert_at,
        helper.make_node(
            "OneHot", ["Bi64", "onehot_depth10", "onehot_values_f32"],
            ["bF"], axis=-1,
        ),
    )
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == "bEq":
                node.input[i] = "bF"
        if node.op_type == "Einsum" and "bF" in node.input:
            equation = next(a for a in node.attribute if a.name == "equation")
            equation.s = equation.s.replace(b"bkrc,bxk", b"bkrc,xk")
    graph.initializer.extend([
        numpy_helper.from_array(np.array(10, np.int64), "onehot_depth10"),
        numpy_helper.from_array(np.array([0.0, 1.0], np.float32), "onehot_values_f32"),
    ])
    remove_value_info(graph, {"Bi", "bEq", "bF", "bF16"})
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / "task205.onnx")


def build222() -> None:
    model = onnx.load(SOURCE / "task222.onnx")
    graph = model.graph
    insert_at = next(i for i, n in enumerate(graph.node) if "selBb" in n.output)
    remove_nodes(graph, {"selBb", "selBf", "selBu"})
    graph.node.insert(
        insert_at,
        helper.make_node(
            "OneHot", ["Bidx", "onehot_depth10", "onehot_values_f16"],
            ["selBf"], axis=-1,
        ),
    )
    graph.node.insert(
        insert_at + 1,
        helper.make_node("Squeeze", ["selBf"], ["selBf_vec"], axes=[0]),
    )
    for node in graph.node:
        for i, name in enumerate(node.input):
            if name == "selBu":
                node.input[i] = "selBf"
            elif name == "selBf" and node.op_type == "Cast":
                node.input[i] = "selBf_vec"
    remove_initializer(graph, "iota10i")
    graph.initializer.extend([
        numpy_helper.from_array(np.array(10, np.int64), "onehot_depth10"),
        numpy_helper.from_array(np.array([0.0, 1.0], np.float16), "onehot_values_f16"),
    ])
    remove_value_info(graph, {"selBb", "selBf", "selBu", "selBf_co"})
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT / "task222.onnx")


if __name__ == "__main__":
    build205()
    build222()
