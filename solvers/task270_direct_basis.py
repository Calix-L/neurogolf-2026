#!/usr/bin/env python3
"""Replace task270's twelve padded basis rows with two indexed gathers."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v192_pool" / "task270.onnx"
OUTPUT = Path(__file__).with_name("task270_direct_basis.onnx")


def basis_indices() -> np.ndarray:
    """Indices into [one, zero, core-color3, core-color7]."""
    one, zero = 0, 1
    core3 = np.arange(2, 13, dtype=np.int32)
    core7 = np.arange(13, 24, dtype=np.int32)

    def padded(core: np.ndarray, before: int) -> np.ndarray:
        return np.concatenate([
            np.full(before, zero, dtype=np.int32),
            core,
            np.full(30 - before - len(core), zero, dtype=np.int32),
        ])

    return np.stack([
        np.concatenate([
            np.full(15, one, dtype=np.int32),
            np.full(15, zero, dtype=np.int32),
        ]),
        padded(core3, 2),
        padded(core7, 2),
        padded(core3, 1),
        padded(core3, 3),
        padded(core7, 1),
        padded(core7, 3),
    ])


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph

    deleted_outputs = {
        # Keep the four centered pads: their ArgMax outputs locate the two
        # colored cores.  Only the eight shifted pads are renderer-only.
        "crow_up3", "crow_down3", "crow_up7", "crow_down7",
        "ccol_left3", "ccol_right3", "ccol_left7", "ccol_right7",
        "row_basis", "col_basis",
    }
    kept = [
        node for node in graph.node
        if not any(output in deleted_outputs for output in node.output)
    ]

    # Place the replacements immediately after the four compact core casts.
    insertion = next(i for i, node in enumerate(kept) if node.output and node.output[0] == "above_prefix3")
    replacements = [
        helper.make_node(
            "Concat", ["one16", "zero16", "row2_core", "row1_core"], ["row_basis_source"],
            axis=1,
        ),
        helper.make_node(
            "Gather", ["row_basis_source", "basis_indices"], ["row_basis"], axis=1,
        ),
        helper.make_node(
            "Concat", ["one16", "zero16", "col2_core", "col1_core"], ["col_basis_source"],
            axis=1,
        ),
        helper.make_node(
            "Gather", ["col_basis_source", "basis_indices"], ["col_basis"], axis=1,
        ),
    ]
    kept[insertion:insertion] = replacements
    del graph.node[:]
    graph.node.extend(kept)

    # The source graph carries inferred rank-2 annotations for these names;
    # Gather now intentionally gives them shape [1, 7, 30].
    retained_info = [
        info for info in graph.value_info
        if info.name not in deleted_outputs | {"row_basis", "col_basis"}
    ]
    del graph.value_info[:]
    graph.value_info.extend(retained_info)

    # The gathered bases retain the leading unit batch dimension.
    final = next(node for node in graph.node if "output" in node.output)
    equation = next(attr for attr in final.attribute if attr.name == "equation")
    equation.s = b"brx,bsy,kr,ks,bk,kd->bdxy"

    removed = {"pad_before1", "pad_before3", "board"}
    initializers = [init for init in graph.initializer if init.name not in removed]
    initializers.extend([
        numpy_helper.from_array(np.zeros((1, 1), dtype=np.float16), "zero16"),
        numpy_helper.from_array(basis_indices(), "basis_indices"),
    ])
    del graph.initializer[:]
    graph.initializer.extend(initializers)

    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
