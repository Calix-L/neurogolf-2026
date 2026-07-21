#!/usr/bin/env python3
"""Prototype task018 2x2 base-11 label packing for c1 anchor extraction.

This first-stage model deliberately keeps the existing dense label canvas for
the component and colour-lookup tail.  It only replaces the 576-cell c1 mask
TopK with a packed 12x12 label code so that coordinate semantics can be gated
independently before the dense label path is removed.
"""

from __future__ import annotations

import copy
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from solvers.opt_common import fast_cost, topological_sort


SOURCE = ROOT / "tmp_v261_exact_rolling" / "task018.onnx"
OUT = Path(__file__).with_name("task018_packed_c1.onnx")


def node(op: str, inputs: list[str], output: str, **attrs) -> onnx.NodeProto:
    return helper.make_node(op, inputs, [output], **attrs)


def build() -> onnx.ModelProto:
    model = onnx.load(SOURCE)
    graph = model.graph
    nodes = list(graph.node)

    # The old chain is exactly:
    # Equal(labels_flat,c1) -> Cast(F16) -> TopK(k=4) -> Cast(I16),Div,Mod.
    old_outputs = {
        "safe_name_85", "sparse_c1_flat", "sparse_c1_values",
        "sparse_c1_indices", "compact_c1_indices16", "sparse_c1_rows",
        "sparse_c1_cols",
    }
    kept = [copy.deepcopy(n) for n in nodes if not any(o in old_outputs for o in n.output)]

    packed_weights = np.zeros((1, 10, 2, 2), np.float32)
    powers = np.asarray([[1, 11], [121, 1331]], np.float32)
    for colour in range(10):
        packed_weights[0, colour] = colour * powers

    additions = {
        "p2_weights": packed_weights,
        "p2_base_i16": np.asarray(11, np.int16),
        "p2_two_i64": np.asarray(2, np.int64),
        "p2_twelve_i64": np.asarray(12, np.int64),
        "p2_twentyfour_i64": np.asarray(24, np.int64),
        "p2_shape144": np.asarray([144], np.int64),
        "p2_code0": np.asarray(1, np.uint8),
        "p2_code1": np.asarray(2, np.uint8),
        "p2_code2": np.asarray(3, np.uint8),
        "p2_code3": np.asarray(4, np.uint8),
        "p2_zero_u8": np.asarray(0, np.uint8),
        "p2_one_i64": np.asarray(1, np.int64),
    }
    graph.initializer.extend(numpy_helper.from_array(value, name) for name, value in additions.items())

    packed = [
        helper.make_node(
            "Conv", ["input", "p2_weights"], ["p2_code_f"],
            kernel_shape=[2, 2], strides=[2, 2], pads=[0, 0, -6, -6],
        ),
        node("Cast", ["p2_code_f"], "p2_code_i16", to=TensorProto.INT16),
        node("Cast", ["safe_name_76"], "p2_c1_i16", to=TensorProto.INT16),
        node("Mod", ["p2_code_i16", "p2_base_i16"], "p2_d0", fmod=0),
        node("Div", ["p2_code_i16", "p2_base_i16"], "p2_q1"),
        node("Mod", ["p2_q1", "p2_base_i16"], "p2_d1", fmod=0),
        node("Div", ["p2_q1", "p2_base_i16"], "p2_q2"),
        node("Mod", ["p2_q2", "p2_base_i16"], "p2_d2", fmod=0),
        node("Div", ["p2_q2", "p2_base_i16"], "p2_d3"),
    ]
    locs = []
    for idx in range(4):
        eq = f"p2_eq{idx}"
        loc = f"p2_loc{idx}"
        packed.extend([
            node("Equal", [f"p2_d{idx}", "p2_c1_i16"], eq),
            node("Where", [eq, f"p2_code{idx}", "p2_zero_u8"], loc),
        ])
        locs.append(loc)
    packed.extend([
        helper.make_node("Max", locs, ["p2_loc"]),
        node("Reshape", ["p2_loc", "p2_shape144"], "p2_loc_flat"),
        node("Cast", ["p2_loc_flat"], "p2_loc_f16", to=TensorProto.FLOAT16),
        helper.make_node(
            "TopK", ["p2_loc_f16", "sparse_k4"],
            ["sparse_c1_values", "p2_block_indices"],
            axis=0, largest=1, sorted=1,
        ),
        node("Cast", ["sparse_c1_values"], "p2_loc64", to=TensorProto.INT64),
        node("Sub", ["p2_loc64", "p2_one_i64"], "p2_offset"),
        node("Div", ["p2_offset", "p2_two_i64"], "p2_offrow"),
        node("Mod", ["p2_offset", "p2_two_i64"], "p2_offcol", fmod=0),
        node("Div", ["p2_block_indices", "p2_twelve_i64"], "p2_blockrow"),
        node("Mod", ["p2_block_indices", "p2_twelve_i64"], "p2_blockcol", fmod=0),
        node("Mul", ["p2_blockrow", "p2_two_i64"], "p2_row0"),
        node("Mul", ["p2_blockcol", "p2_two_i64"], "p2_col0"),
        node("Add", ["p2_row0", "p2_offrow"], "sparse_c1_rows"),
        node("Add", ["p2_col0", "p2_offcol"], "sparse_c1_cols"),
        node("Mul", ["sparse_c1_rows", "p2_twentyfour_i64"], "p2_flat0"),
        node("Add", ["p2_flat0", "sparse_c1_cols"], "sparse_c1_indices"),
        node("Cast", ["sparse_c1_indices"], "compact_c1_indices16", to=TensorProto.FLOAT16),
    ])

    del graph.node[:]
    graph.node.extend(kept + packed)
    model = topological_sort(model)
    # Preserve the source model's explicit shapes for dynamic Slice/Pad paths.
    # Re-inferring from an empty value_info table makes those legal fixed-size
    # paths symbolic and therefore unscorable by the official memory profiler.
    model = shape_inference.infer_shapes(model, strict_mode=False)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUT.parent.mkdir(exist_ok=True)
    result = build()
    onnx.save(result, OUT)
    print("nodes", len(result.graph.node))
    print("fast_cost", fast_cost(OUT.read_bytes()))
