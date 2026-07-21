#!/usr/bin/env python3
"""Conservative task017 compaction that preserves ORT-tested ranks."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "solvers_agent_task017_sparse_direct" / "task017_border_conv_p10.onnx"
OUTPUT = HERE / "task017_broadcast_maxmod_safe.onnx"


def build():
    model = onnx.load(SOURCE)
    arrays = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    nodes = []
    for node in model.graph.node:
        output = node.output[0]
        if output == "all_counts":
            nodes.extend([
                helper.make_node("ArgMax", ["phase_updates"], ["selected_mod_index"], axis=0, keepdims=0),
                helper.make_node("Gather", ["phase_updates", "selected_mod_index"], ["selected_mod_u8"], axis=0),
                helper.make_node("Cast", ["selected_mod_u8"], ["selected_mod_i64"], to=TensorProto.INT64),
                helper.make_node("Sub", ["selected_mod_i64", "four_i64"], ["selected_mod_id"]),
                helper.make_node("Gather", ["mod_values", "selected_mod_id"], ["selected_mod"], axis=0),
            ])
            continue
        if output in {
            "color_counts", "color_counts_u8", "selected_hist_w", "selected_hist_b",
            "hist_logits0", "hist_logits", "mod_id", "mod_id_scalar", "selected_mod",
        }:
            continue
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    # Pair-left contains six identical rows.  One [20] row broadcasts against
    # pair-right's [6,20], preserving every comparison exactly.
    pair_left = arrays["pair_left"][0].astype(np.int64)
    used = {name for node in nodes for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used and item.name != "pair_left"]
    kept.append(numpy_helper.from_array(pair_left, "pair_left"))
    kept.append(numpy_helper.from_array(np.array(4, dtype=np.int64), "four_i64"))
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
