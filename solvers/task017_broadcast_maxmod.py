#!/usr/bin/env python3
"""Compact task017 period recovery with broadcast probes and direct max modulus."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "solvers_agent_task017_sparse_direct" / "task017_border_conv_p10.onnx"
OUTPUT = HERE / "task017_broadcast_maxmod.onnx"


def init_map(model):
    return {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}


def build():
    model = onnx.load(SOURCE)
    old = init_map(model)
    node_by_output = {node.output[0]: node for node in model.graph.node}

    # Remove every singleton dimension from the two length-21 border vectors.
    squeeze_top = np.asarray([0, 1, 2], dtype=np.int64)
    squeeze_left = np.asarray([0, 1, 3], dtype=np.int64)

    # All six candidates compare against the same base positions.  Gather the
    # base once and broadcast it against the six shifted rows.
    pair_left = old["pair_left"][0].astype(np.int64)
    pair_right = old["pair_right"].astype(np.int64)

    nodes = []
    for node in model.graph.node:
        output = node.output[0]
        if output == "border_labels":
            node.attribute[0].i = 0
        elif output == "pair_a":
            node.attribute[0].i = 0
        elif output == "pair_b":
            node.attribute[0].i = 0
        elif output == "period_mismatch":
            # [6, 20] -> [6]
            node.input[1] = "period_axis"
        elif output == "length_id_2d":
            node.output[0] = "length_id"
            for attr in node.attribute:
                if attr.name == "axis":
                    attr.i = 0
        elif output == "length_id":
            # The preceding ArgMin is scalar after the rank compaction.
            continue
        elif output == "phase_updates":
            # phase_observed is already a flat [21] vector.
            continue
        elif output == "phase_palette":
            node.input[2] = "phase_observed"
        elif output == "all_counts":
            # The output palette is exactly 1..M; at least one border exposes M.
            nodes.extend([
                helper.make_node("ReduceMax", ["phase_observed"], ["selected_mod_u8"], keepdims=0),
                helper.make_node("Cast", ["selected_mod_u8"], ["selected_mod"], to=TensorProto.INT8),
            ])
            continue
        elif output in {
            "color_counts", "color_counts_u8", "selected_hist_w", "selected_hist_b",
            "hist_logits0", "hist_logits", "mod_id", "mod_id_scalar", "selected_mod",
        }:
            continue
        nodes.append(node)

    # Rewrite references renamed above.
    for node in nodes:
        node.input[:] = ["length_id" if name == "length_id_2d" else name for name in node.input]

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    replacements = {
        "squeeze_top": squeeze_top,
        "squeeze_left": squeeze_left,
        "pair_left": pair_left,
        "pair_right": pair_right,
        "period_axis": np.asarray([1], dtype=np.int64),
    }
    used = {name for node in nodes for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used and item.name not in replacements]
    kept.extend(numpy_helper.from_array(value, name) for name, value in replacements.items() if name in used)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    HERE.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
