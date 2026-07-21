#!/usr/bin/env python3
"""Replace task017's learned modulus classifier with visible max colour."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "solvers_agent_task017_sparse_direct" / "task017_border_conv_p10.onnx"
OUTPUT = HERE / "task017_maxmod_only.onnx"


def build():
    model = onnx.load(SOURCE)
    nodes = []
    for node in model.graph.node:
        output = node.output[0]
        if output == "color_counts":
            nodes.extend([
                helper.make_node("ArgMax", ["phase_updates"], ["selected_mod_index"], axis=0, keepdims=0),
                helper.make_node("Gather", ["phase_updates", "selected_mod_index"], ["selected_mod_u8"], axis=0),
                helper.make_node("Cast", ["selected_mod_u8"], ["selected_mod_i64"], to=TensorProto.INT64),
                helper.make_node("Sub", ["selected_mod_i64", "four_i64"], ["selected_mod_id"]),
                helper.make_node("Gather", ["mod_values", "selected_mod_id"], ["selected_mod_raw"], axis=0),
                helper.make_node("ReduceMin", ["all_counts", "axes_01"], ["visible_zero_f"], keepdims=0),
                helper.make_node("Cast", ["visible_zero_f"], ["visible_zero"], to=TensorProto.INT8),
                helper.make_node("Add", ["selected_mod_raw", "visible_zero"], ["selected_mod"]),
            ])
            continue
        if output in {
            "color_counts_u8", "selected_hist_w", "selected_hist_b",
            "hist_logits0", "hist_logits", "mod_id", "mod_id_scalar", "selected_mod",
        }:
            continue
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    kept.append(onnx.numpy_helper.from_array(__import__("numpy").array(4, dtype="int64"), "four_i64"))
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
