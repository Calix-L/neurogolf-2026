#!/usr/bin/env python3
"""Losslessly compact task066's safe turn-priority selector."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v113" / "task066.onnx"
OUT_DIR = ROOT / "solvers_agent_task066_repair_exact"
OUT = OUT_DIR / "task066.onnx"


def main():
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    by_output = {n.output[0]: n for n in nodes}

    # (col<c2) OR (col>c2+2) is exactly UINT8(col-c2)>2 because the left
    # branch wraps to a large unsigned value.
    outer_diff = by_output["c2p2_select"]
    outer_diff.op_type = "Sub"
    del outer_diff.attribute[:]
    outer_diff.input[:] = ["cols_i", "c2_u"]
    outer_diff.output[0] = "outer_diff_u8"
    outer = by_output["turn_lt_c2"]
    outer.op_type = "Greater"
    del outer.attribute[:]
    outer.input[:] = ["outer_diff_u8", "two_u8"]
    outer.output[0] = "turn_outer"
    remove = {"turn_gt_c2p2", "turn_outer"}
    # The old node named turn_outer is removed; the rewritten Greater above
    # now owns that tensor name.
    old_turn_outer = by_output["turn_outer"]
    remove_nodes = {id(by_output["turn_gt_c2p2"]), id(old_turn_outer)}
    by_output["turn_priority"].input[:] = ["turn_common", "turn_outer"]

    # A priority candidate scores 2, an ordinary valid candidate scores 1.
    # ArgMax therefore implements the old conditional choice without scalar
    # ReduceMax/Equal and a 20-element Where.
    score = by_output["turn_priority_any_u8"]
    score.op_type = "Add"
    del score.attribute[:]
    score.input[:] = ["valid_u8_for_argmax", "turn_priority_u8"]
    score.output[0] = "turn_choice_u8"
    remove_nodes.update({id(by_output["turn_priority_any"]), id(by_output["turn_choice_u8"])})

    # ArgMax already produces INT64 [1,1], so OneHot directly yields the
    # required [1,1,20] UINT8 turn mask.
    selected = by_output["selected_turn_b"]
    selected.op_type = "OneHot"
    del selected.attribute[:]
    selected.attribute.append(helper.make_attribute("axis", -1))
    selected.input[:] = ["m_99_i64_2d", "depth20_i64", "onehot_u8"]
    selected.output[0] = "selected_turn_u8"
    remove_nodes.add(id(by_output["selected_turn_u8"]))

    kept = [n for n in nodes if id(n) not in remove_nodes]
    del model.graph.node[:]
    model.graph.node.extend(kept)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(20, dtype=np.int64), "depth20_i64"),
        numpy_helper.from_array(np.asarray([0, 1], dtype=np.uint8), "onehot_u8"),
    ])
    onnx.checker.check_model(model, full_check=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
