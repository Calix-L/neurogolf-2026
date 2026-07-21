#!/usr/bin/env python3
"""Batch task054's four exact horizontal and vertical segment scans."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task054_fast" / "task054_shape_compact.onnx"
TARGET = Path(__file__).resolve().parent / "task054_vector_segments.onnx"


def node(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    nodes = old[:108]
    nodes.extend(old[index] for index in [
        *range(108, 114),
        *range(135, 142),
        *range(163, 176),
        *range(199, 206),
    ])

    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([1, 1, 4, 1], np.int64), name="vs_shape4"),
        numpy_helper.from_array(np.ones((1, 1, 4, 1), np.bool_), name="vs_true4"),
    ])

    nodes.extend([
        node("Concat", ["safe_name_170", "safe_name_203", "safe_name_239", "safe_name_272"],
             "safe_name_308", axis=0),
        node("Concat", ["safe_name_173", "safe_name_208", "safe_name_242", "safe_name_282"],
             "vs_cols4", axis=0),
        node("Reshape", ["safe_name_308", "vs_shape4"], "vs_rows4d"),
        node("Reshape", ["vs_cols4", "vs_shape4"], "vs_cols4d"),
        # Exact box-color lines through each marker.  Unlike global row/column
        # occupancy, these preserve the fixed three-overlapping-box example.
        node("Gather", ["safe_name_58", "safe_name_308"], "vs_h_local", axis=2),
        node("Gather", ["safe_name_58", "vs_cols4"], "vs_v_local_raw", axis=3),
        node("Transpose", ["vs_v_local_raw"], "vs_v_local", perm=[0, 1, 3, 2]),
        # Marker centers are not box-color pixels.  Set just the seed position
        # true before labeling complement runs.
        node("ScatterElements", ["vs_h_local", "vs_cols4d", "vs_true4"],
             "vs_h_allowed", axis=3),
        node("ScatterElements", ["vs_v_local", "vs_rows4d", "vs_true4"],
             "vs_v_allowed", axis=3),
        node("Where", ["vs_h_allowed", "safe_name_44", "safe_name_45"], "vs_h_gap"),
        node("Where", ["vs_v_allowed", "safe_name_44", "safe_name_45"], "vs_v_gap"),
        node("CumSum", ["vs_h_gap", "safe_name_32"], "vs_h_labels"),
        node("CumSum", ["vs_v_gap", "safe_name_32"], "vs_v_labels"),
        node("GatherElements", ["vs_h_labels", "vs_cols4d"], "vs_h_seed_labels", axis=3),
        node("GatherElements", ["vs_v_labels", "vs_rows4d"], "vs_v_seed_labels", axis=3),
        node("Equal", ["vs_h_labels", "vs_h_seed_labels"], "vs_h_same"),
        node("Equal", ["vs_v_labels", "vs_v_seed_labels"], "vs_v_same"),
        # Intersecting with the original box-color line removes the one gap
        # cell that shares the following segment label, and intentionally
        # leaves marker centers for the later star stencil.
        node("And", ["vs_h_same", "vs_h_local"], "vs_h_domain"),
        node("And", ["vs_v_same", "vs_v_local"], "vs_v_domain"),
        node("Concat", ["task054_true_1", "task054_true_1", "safe_name_245", "safe_name_245"],
             "safe_name_333", axis=0),
        node("Reshape", ["safe_name_166", "safe_name_16"], "vs_hflag"),
        node("Reshape", ["safe_name_163", "safe_name_16"], "vs_vflag"),
        node("And", ["safe_name_333", "vs_hflag"], "vs_h_enabled4"),
        node("And", ["safe_name_333", "vs_vflag"], "vs_v_enabled4"),
        node("Reshape", ["vs_h_enabled4", "vs_shape4"], "vs_h_enabled"),
        node("Reshape", ["vs_v_enabled4", "vs_shape4"], "vs_v_enabled"),
        node("And", ["vs_h_domain", "vs_h_enabled"], "vs_h_lines"),
        node("And", ["vs_v_domain", "vs_v_enabled"], "vs_v_lines"),
        node("Cast", ["vs_h_lines"], "vs_h_lines_u8", to=TensorProto.UINT8),
        node("Cast", ["vs_v_lines"], "vs_v_lines_u8", to=TensorProto.UINT8),
        node("Flatten", ["vs_h_lines_u8"], "safe_name_307", axis=3),
        node("Transpose", ["vs_v_lines_u8"], "safe_name_313", perm=[0, 1, 3, 2]),
    ])

    nodes.extend(old[index] for index in range(230, 233))
    nodes.extend(old[index] for index in range(235, 256))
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
