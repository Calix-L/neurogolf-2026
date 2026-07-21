#!/usr/bin/env python3
"""Narrow task054 reference-coordinate arithmetic to UINT8.

All six box-center chains operate on coordinates in [0, 29].  ArgMax must
produce INT64, but their Add/Div/Add tails and the dynamic 5x5 reference-mask
bounds can remain UINT8.  The two selected reference coordinates are cast back
to INT64 only before the downstream Gather/Scatter index paths.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v222_pool" / "task054.onnx"
OUT = Path(__file__).resolve().parent / "task054_narrow_coords.onnx"


def replace_initializer(model: onnx.ModelProto, name: str, value: np.ndarray) -> None:
    for index, item in enumerate(model.graph.initializer):
        if item.name == name:
            model.graph.initializer[index].CopyFrom(numpy_helper.from_array(value, name))
            return
    raise KeyError(name)


def main() -> None:
    model = onnx.load(BASE)
    graph = model.graph

    # These coordinate ramps are used only by the dynamic reference-mask
    # comparisons, whose scalar bounds are narrowed below.
    replace_initializer(
        model, "safe_name_30", np.arange(30, dtype=np.uint8).reshape(1, 1, 30, 1)
    )
    replace_initializer(
        model, "safe_name_31", np.arange(30, dtype=np.uint8).reshape(1, 1, 1, 30)
    )
    graph.initializer.extend(
        [
            numpy_helper.from_array(np.asarray([1], dtype=np.uint8), "coord_one_i8"),
            numpy_helper.from_array(np.asarray([2], dtype=np.uint8), "coord_two_i8"),
            numpy_helper.from_array(np.asarray([3], dtype=np.uint8), "coord_three_i8"),
            numpy_helper.from_array(np.asarray([21], dtype=np.uint8), "coord_21_i8"),
        ]
    )

    # Each pair of ArgMax results is averaged and shifted.  Insert the narrow
    # casts directly after ArgMax and route only the coordinate arithmetic to
    # the narrow values.
    chain_specs = [
        ("safe_name_96", "safe_name_98", "safe_name_99", "safe_name_100", "safe_name_101", "coord_one_i8"),
        ("safe_name_104", "safe_name_106", "safe_name_107", "safe_name_108", "safe_name_109", "coord_21_i8"),
        ("safe_name_112", "safe_name_114", "safe_name_115", "safe_name_116", "safe_name_117", "coord_21_i8"),
        ("safe_name_120", "safe_name_122", "safe_name_123", "safe_name_124", "safe_name_125", "coord_one_i8"),
        ("safe_name_128", "safe_name_130", "safe_name_131", "safe_name_132", "safe_name_133", "coord_21_i8"),
        ("safe_name_136", "safe_name_138", "safe_name_139", "safe_name_140", "safe_name_141", "coord_21_i8"),
    ]
    nodes = list(graph.node)
    for left, right, added, divided, shifted, shift_const in chain_specs:
        add_node = next(node for node in nodes if node.output == [added])
        div_node = next(node for node in nodes if node.output == [divided])
        shift_node = next(node for node in nodes if node.output == [shifted])
        left_i8, right_i8 = f"{left}_i8", f"{right}_i8"
        add_node.input[:] = [left_i8, right_i8]
        div_node.input[1] = "coord_two_i8"
        shift_node.input[1] = shift_const
        for source, target in ((left, left_i8), (right, right_i8)):
            producer_index = next(i for i, node in enumerate(nodes) if node.output == [source])
            nodes.insert(
                producer_index + 1,
                helper.make_node("Cast", [source], [target], to=TensorProto.UINT8),
            )

    # The selected reference center and its 5x5 bounds remain narrow through
    # the row/column comparisons.
    for output in ("ref_r0", "ref_c0"):
        node = next(node for node in nodes if node.output == [output])
        node.input[1] = "coord_two_i8"
    for output in ("ref_r1", "ref_c1"):
        node = next(node for node in nodes if node.output == [output])
        node.input[1] = "coord_three_i8"

    # Cast back only after the reference mask has consumed the INT8 centers.
    mask_index = next(i for i, node in enumerate(nodes) if node.output == ["safe_name_92"])
    nodes[mask_index + 1 : mask_index + 1] = [
        helper.make_node("Cast", ["safe_name_144"], ["selected_ref_row_i64"], to=TensorProto.INT64),
        helper.make_node("Cast", ["safe_name_145"], ["selected_ref_col_i64"], to=TensorProto.INT64),
        helper.make_node("Cast", ["ref_r0"], ["ref_r0_i64"], to=TensorProto.INT64),
        helper.make_node("Cast", ["ref_c0"], ["ref_c0_i64"], to=TensorProto.INT64),
    ]
    for node in nodes[mask_index + 5 :]:
        node.input[:] = [
            "selected_ref_row_i64" if name == "safe_name_144" else
            "selected_ref_col_i64" if name == "safe_name_145" else name
            for name in node.input
        ]
        node.input[:] = [
            "ref_r0_i64" if name == "ref_r0" else
            "ref_c0_i64" if name == "ref_c0" else name
            for name in node.input
        ]

    del graph.node[:]
    graph.node.extend(nodes)
    used_inputs = {name for node in graph.node for name in node.input}
    for initializer in list(graph.initializer):
        if initializer.name not in used_inputs:
            graph.initializer.remove(initializer)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
