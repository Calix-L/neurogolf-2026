"""Strict front-end/index compaction of the v173 task002 bitset flood graph."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
SRC = ROOT / "tmp_v173_followup" / "task002.onnx"
OUT = HERE / "task002_compact_front.onnx"


def tensor(name: str, value: np.ndarray) -> onnx.TensorProto:
    return numpy_helper.from_array(value, name=name)


def main() -> None:
    model = onnx.load(SRC)
    old_nodes = list(model.graph.node)
    old_init = {item.name: item for item in model.graph.initializer}

    front = [
        # A real row contains at least one active one-hot cell; padded rows are
        # entirely zero.  Max over channel/width is exactly the old sum's
        # zero-vs-positive support test used by select_last_index ArgMax.
        helper.make_node("ReduceMax", ["input", "row_reduce_axes"], ["row_support"], keepdims=0),
        deepcopy(old_nodes[1]),
        helper.make_node("GreaterOrEqual", ["n_minus_one", "thirteen_i64"], ["use_twenty_rows"]),
        helper.make_node(
            "Where", ["use_twenty_rows", "nineteen_i64", "n_minus_one"], ["work_n_minus_one"]
        ),
        helper.make_node("Add", ["work_n_minus_one", "one_i64"], ["work_n"]),
        deepcopy(old_nodes[6]),
        deepcopy(old_nodes[7]),
        deepcopy(old_nodes[8]),
        deepcopy(old_nodes[9]),
        deepcopy(old_nodes[10]),
        deepcopy(old_nodes[11]),
        deepcopy(old_nodes[12]),
        deepcopy(old_nodes[13]),
        # clamp(i-2,0) = up1[up1[i]], and the same self-composition gives
        # distances 4 and the corresponding clamped downward maps.
        helper.make_node("Gather", ["safe_name_6", "safe_name_6"], ["safe_name_7"], axis=0),
        helper.make_node("Gather", ["safe_name_7", "safe_name_7"], ["safe_name_8"], axis=0),
        deepcopy(old_nodes[18]),
        deepcopy(old_nodes[19]),
        helper.make_node("Gather", ["safe_name_9", "safe_name_9"], ["safe_name_10"], axis=0),
        helper.make_node("Gather", ["safe_name_10", "safe_name_10"], ["safe_name_11"], axis=0),
        # ORT 1.24 has no Where kernel for uint32, so retain the compact and
        # fully supported scatter construction for the boundary bit masks.
        deepcopy(old_nodes[24]),
        deepcopy(old_nodes[25]),
        deepcopy(old_nodes[26]),
        deepcopy(old_nodes[27]),
        deepcopy(old_nodes[28]),
        deepcopy(old_nodes[29]),
    ]
    nodes = front + [deepcopy(node) for node in old_nodes[30:]]
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    additions = {
        "row_reduce_axes": tensor("row_reduce_axes", np.array([1, 3], np.int64)),
        "thirteen_i64": tensor("thirteen_i64", np.array([13], np.int64)),
        "nineteen_i64": tensor("nineteen_i64", np.array([19], np.int64)),
    }
    used = {name for node in nodes for name in node.input if name}
    del model.graph.initializer[:]
    model.graph.initializer.extend(
        [deepcopy(item) for name, item in old_init.items() if name in used]
        + [item for name, item in additions.items() if name in used]
    )

    produced = {name for node in nodes for name in node.output if name}
    retained_vi = [deepcopy(item) for item in model.graph.value_info if item.name in produced]
    del model.graph.value_info[:]
    model.graph.value_info.extend(retained_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
