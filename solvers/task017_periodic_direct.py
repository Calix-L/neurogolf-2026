#!/usr/bin/env python3
"""Compact task017's periodic detector and modulus recovery on the v210 graph."""

from pathlib import Path
import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v210_pool" / "task017.onnx"
OUT = Path(__file__).resolve().parent / "task017_periodic_direct.onnx"


CLASSIFIER_OUTPUTS = {
    "color_counts",
    "color_counts_u8",
    "amb_length_id",
    "selected_hist_w",
    "selected_hist_b",
    "hist_logits0",
    "hist_logits",
    "amb_mod_id_1d",
    "amb_mod_id_1d__pre_index_narrow",
    "amb_mod_id_u8",
    "amb_mod",
    "colors_present",
    "colors_present_i32",
    "color_count_1d",
    "color_count",
    "present_color_ids",
    "max_color_1d",
    "max_color",
    "max_is_three",
    "default_mod",
    "max_is_six",
    "length_is_six",
    "has_six_colors",
    "exact_mod_six",
    "long_max6_mod",
    "base_mod",
    "short_length",
    "ambiguous",
    "selected_mod_u8",
    "selected_mod",
}


def main() -> None:
    compact_rank = os.environ.get("TASK017_COMPACT_RANK", "0") == "1"
    int32_phase = os.environ.get("TASK017_INT32_PHASE", "0") == "1"
    model = onnx.load(BASE)
    old = {init.name: numpy_helper.to_array(init) for init in model.graph.initializer}
    nodes = [
        helper.make_node("ReduceSum", ["input"], ["weight_sum"], name="weight_sum", keepdims=0),
        helper.make_node("Sub", ["weight_sum", "weight_sum"], ["weight_zero"], name="weight_zero"),
        helper.make_node(
            "Add",
            ["channel_ids_f", "weight_zero"],
            ["dynamic_channel_ids_f"],
            name="dynamic_channel_ids_f",
        ),
    ]
    for node in model.graph.node:
        out = node.output[0] if node.output else ""

        if out in {"top_f4", "left_f4"}:
            node.input[1] = "dynamic_channel_ids_f"

        if compact_rank and out == "border_labels":
            for attr in node.attribute:
                if attr.name == "axis":
                    attr.i = 0
        elif compact_rank and out in {"pair_a", "pair_b"}:
            for attr in node.attribute:
                if attr.name == "axis":
                    attr.i = 0
        elif compact_rank and out == "length_id_2d":
            node.output[0] = "length_id"
            for attr in node.attribute:
                if attr.name == "axis":
                    attr.i = 0
        elif compact_rank and out == "length_id":
            continue
        elif compact_rank and out == "phase_updates":
            continue
        elif compact_rank and out == "phase_palette":
            node.input[2] = "phase_observed"

        if int32_phase and out == "phases_i64":
            for attr in node.attribute:
                if attr.name == "to":
                    attr.i = TensorProto.INT32
            nodes.append(node)
            continue

        if out == "all_counts":
            # The recovered border is guaranteed to expose M.  Dynamic Conv
            # weights above keep this additional consumer off the unsafe NCHWc
            # constant-weight path.
            nodes.extend(
                [
                    helper.make_node("ReduceMax", ["phase_observed"], ["direct_mod_u8"], name="direct_mod_u8", keepdims=0),
                    helper.make_node("Cast", ["direct_mod_u8"], ["selected_mod"], name="selected_mod", to=TensorProto.INT8),
                ]
            )
            continue
        if out in CLASSIFIER_OUTPUTS:
            continue

        nodes.append(node)

    if compact_rank:
        for node in nodes:
            node.input[:] = ["length_id" if name == "length_id_2d" else name for name in node.input]

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    replacements = (
        {
            "squeeze_top": np.asarray([0, 1, 2], dtype=np.int64),
            "squeeze_left": np.asarray([0, 1, 3], dtype=np.int64),
        }
        if compact_rank
        else {}
    )
    for i, init in enumerate(model.graph.initializer):
        if init.name in replacements:
            model.graph.initializer[i].CopyFrom(
                numpy_helper.from_array(replacements[init.name], init.name)
            )
    used = {name for node in nodes for name in node.input if name}
    kept = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    del model.graph.value_info[:]
    model.producer_name = "codex-task017-periodic-direct-v210"
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
