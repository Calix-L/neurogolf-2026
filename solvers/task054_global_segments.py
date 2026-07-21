#!/usr/bin/env python3
"""Vectorize task054's eight per-star line segment scans into two global scans."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task054_fast" / "task054_shape_compact.onnx"
TARGET = Path(__file__).resolve().parent / "task054_global_segments.onnx"


def node(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)

    # Trusted prefix: colors, reference-star removal, direction/color decode.
    nodes = old[:108]

    # Keep only the coordinate extraction from the old four repeated branches.
    coordinate_nodes = [
        *range(108, 114),                 # first marker
        *range(135, 142),                 # last marker
        *range(163, 176),                 # erase those two, find third
        *range(199, 206),                 # fourth marker / fallback
    ]
    nodes.extend(old[index] for index in coordinate_nodes)

    # The boxes are unions of long rectangles.  Along each axis, an occupied
    # run is a complete flag domain.  Label all row runs and all column runs
    # once, then broadcast-compare the labels at all four marker coordinates.
    nodes.extend([
        # ReduceMax has no bool kernel in ORT 1.24, so share one compact u8
        # materialization between both axis reductions.
        node("Cast", ["safe_name_58"], "gs_box_u8", to=TensorProto.UINT8),
        node("ReduceMax", ["gs_box_u8"], "gs_row_occ_u8", axes=[3], keepdims=1),
        node("ReduceMax", ["gs_box_u8"], "gs_col_occ_u8", axes=[2], keepdims=1),
        node("Cast", ["gs_row_occ_u8"], "gs_row_occ", to=TensorProto.BOOL),
        node("Cast", ["gs_col_occ_u8"], "gs_col_occ", to=TensorProto.BOOL),
        node("Where", ["gs_row_occ", "safe_name_44", "safe_name_45"], "gs_row_gap"),
        node("Where", ["gs_col_occ", "safe_name_44", "safe_name_45"], "gs_col_gap"),
        node("CumSum", ["gs_row_gap", "safe_name_13"], "gs_row_labels"),
        node("CumSum", ["gs_col_gap", "safe_name_32"], "gs_col_labels"),
        node("Transpose", ["gs_row_labels"], "gs_row_labels_t", perm=[0, 1, 3, 2]),
        node("Transpose", ["gs_row_occ"], "gs_row_occ_t", perm=[0, 1, 3, 2]),
        node("Concat", ["safe_name_170", "safe_name_203", "safe_name_239", "safe_name_272"],
             "safe_name_308", axis=0),
        node("Concat", ["safe_name_173", "safe_name_208", "safe_name_242", "safe_name_282"],
             "gs_cols4", axis=0),
        node("Gather", ["gs_row_labels", "safe_name_308"], "gs_row_seed_labels", axis=2),
        node("Gather", ["gs_col_labels", "gs_cols4"], "gs_col_seed_labels_raw", axis=3),
        node("Transpose", ["gs_col_seed_labels_raw"], "gs_col_seed_labels",
             perm=[0, 1, 3, 2]),
        node("Equal", ["gs_row_seed_labels", "gs_row_labels_t"], "gs_row_same"),
        node("Equal", ["gs_col_seed_labels", "gs_col_labels"], "gs_col_same"),
        node("And", ["gs_row_same", "gs_row_occ_t"], "gs_row_domain"),
        node("And", ["gs_col_same", "gs_col_occ"], "gs_col_domain"),
        node("Gather", ["safe_name_58", "safe_name_308"], "gs_h_local", axis=2),
        node("Gather", ["safe_name_58", "gs_cols4"], "gs_v_local_raw", axis=3),
        node("Transpose", ["gs_v_local_raw"], "gs_v_local", perm=[0, 1, 3, 2]),
        # Marker three/four may be absent.  This vector is also reused by the
        # unchanged final 3x3 star stencil path.
        node("Concat", ["task054_true_1", "task054_true_1", "safe_name_245", "safe_name_245"],
             "safe_name_333", axis=0),
        node("Reshape", ["safe_name_166", "safe_name_16"], "gs_hflag"),
        node("Reshape", ["safe_name_163", "safe_name_16"], "gs_vflag"),
        node("And", ["safe_name_333", "gs_hflag"], "gs_h_enabled4"),
        node("And", ["safe_name_333", "gs_vflag"], "gs_v_enabled4"),
        node("Unsqueeze", ["gs_h_enabled4", "safe_name_33"], "gs_h_enabled_1"),
        node("Unsqueeze", ["gs_h_enabled_1", "safe_name_33"], "gs_h_enabled_2"),
        node("Unsqueeze", ["gs_h_enabled_2", "safe_name_32"], "gs_h_enabled"),
        node("Unsqueeze", ["gs_v_enabled4", "safe_name_33"], "gs_v_enabled_1"),
        node("Unsqueeze", ["gs_v_enabled_1", "safe_name_33"], "gs_v_enabled_2"),
        node("Unsqueeze", ["gs_v_enabled_2", "safe_name_32"], "gs_v_enabled"),
        node("And", ["gs_col_domain", "gs_h_local"], "gs_h_scoped"),
        node("And", ["gs_row_domain", "gs_v_local"], "gs_v_scoped"),
        node("And", ["gs_h_scoped", "gs_h_enabled"], "gs_h_lines"),
        node("And", ["gs_v_scoped", "gs_v_enabled"], "gs_v_lines"),
        node("Cast", ["gs_h_lines"], "gs_h_lines_u8", to=TensorProto.UINT8),
        node("Cast", ["gs_v_lines"], "gs_v_lines_u8", to=TensorProto.UINT8),
        node("Flatten", ["gs_h_lines_u8"], "safe_name_307", axis=3),
        node("Transpose", ["gs_v_lines_u8"], "safe_name_313", perm=[0, 1, 3, 2]),
    ])

    # Reuse the original sparse horizontal/vertical union renderer, skipping
    # the old per-star mask concatenations that the vectorized path replaces.
    nodes.extend(old[index] for index in range(230, 233))
    nodes.extend(old[index] for index in range(235, 256))
    # safe_name_333 is already produced above.
    nodes.extend(old[index] for index in range(257, 263))

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]
    used = {name for item in nodes for name in item.input}
    initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
