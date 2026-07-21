#!/usr/bin/env python3
"""Replace task219 cumulative labels and five searches with one TopK."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


HERE = Path(__file__).resolve().parent
SOURCE = HERE / "task219_u8starts_labels_i8idx_fused_masks.onnx"
OUTPUT = HERE / "task219_topk_runs_i8idx_fused_masks.onnx"

LABEL_CHAIN = {
    "occupied_prev", "mul_23",
    "mul_23_f16", "cum_25", "cas_26",
    "equ_157", "cas_158", "arg_161",
    "equ_233", "cas_234", "red_236", "arg_237",
    "equ_309", "cas_310", "red_312", "arg_313",
    "equ_385", "cas_386", "red_388", "arg_389",
    "equ_461", "cas_462", "red_464", "arg_465",
}


def main() -> None:
    model = onnx.load(SOURCE)
    bypass_flags = {
        "gat_379_updates_clip_active_flag_b": "red_312",
        "gat_531_updates_clip_active_flag_b": "red_464",
        "gat_303_updates_clip_active_flag_b": "red_236_b",
        "gat_455_updates_clip_active_flag_b": "red_388",
    }
    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in LABEL_CHAIN or out in bypass_flags:
            continue
        if out == "arg_28":
            nodes.extend([
                helper.make_node("Greater", ["squ_12", "con_20"], ["run_start_b"]),
                helper.make_node("Where", ["run_start_b", "run_priority_f16", "zero_f16"],
                                 ["run_scores_f16"]),
                helper.make_node("TopK", ["run_scores_f16", "top6_k"],
                                 ["top6_values", "top6_indices"], axis=0,
                                 largest=1, sorted=1),
                helper.make_node("Greater", ["top6_values", "zero_f16"], ["top6_present_b"]),
                helper.make_node("Gather", ["top6_indices", "k_13"], ["arg_28"]),
                helper.make_node("Gather", ["top6_indices", "top_idx1"], ["arg_161"]),
                helper.make_node("Gather", ["top6_indices", "top_idx2"], ["arg_237"]),
                helper.make_node("Gather", ["top6_present_b", "top_idx2_vec"], ["red_236_b"]),
                helper.make_node("Cast", ["red_236_b"], ["red_236"], to=TensorProto.UINT8),
                helper.make_node("Gather", ["top6_indices", "three_vec_i64"], ["arg_313"]),
                helper.make_node("Gather", ["top6_present_b", "three_vec_i64"], ["red_312"]),
                helper.make_node("Gather", ["top6_indices", "top_idx4_vec"], ["arg_389"]),
                helper.make_node("Gather", ["top6_present_b", "top_idx4_vec"], ["red_388"]),
                helper.make_node("Gather", ["top6_indices", "top_idx5_vec"], ["arg_465"]),
                helper.make_node("Gather", ["top6_present_b", "top_idx5_vec"], ["red_464"]),
            ])
        else:
            nodes.append(deepcopy(node))

    for node in nodes:
        node.input[:] = [bypass_flags.get(x, x) for x in node.input]
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.arange(15, 0, -1, dtype=np.float16), "run_priority_f16"),
        numpy_helper.from_array(np.asarray([6], np.int64), "top6_k"),
        numpy_helper.from_array(np.asarray(0, np.float16), "zero_f16"),
        numpy_helper.from_array(np.asarray(1, np.int64), "top_idx1"),
        numpy_helper.from_array(np.asarray(2, np.int64), "top_idx2"),
        numpy_helper.from_array(np.asarray([2], np.int64), "top_idx2_vec"),
        numpy_helper.from_array(np.asarray([4], np.int64), "top_idx4_vec"),
        numpy_helper.from_array(np.asarray([5], np.int64), "top_idx5_vec"),
    ])
    used = {x for node in nodes for x in node.input if x}
    kept = [deepcopy(x) for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    fixed_3x10 = {
        "squ_215", "gat_227_updates_clip", "squ_367", "gat_379_updates_clip",
        "squ_519", "gat_531_updates_clip", "squ_291", "gat_303_updates_clip",
        "gat_455_updates_clip",
    }
    for value in model.graph.value_info:
        if value.name in fixed_3x10:
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            shape.dim.add().dim_value = 3
            shape.dim.add().dim_value = 10
        elif value.name == "all_scatter_updates":
            shape = value.type.tensor_type.shape
            del shape.dim[:]
            shape.dim.add().dim_value = 15
            shape.dim.add().dim_value = 10
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
