#!/usr/bin/env python3
"""Factor task366's full 30x30 color projection into an L-shaped union.

The solver only consumes either the left 17 columns or the top 15 rows.  A
30x17 vertical strip plus the non-overlapping 15x13 top-right tail therefore
cover every requested element without materializing the full 30x30 grid.
"""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v215_pool" / "task366.onnx"
OUT = ROOT / "tmp_fused_lshape_v215_task366" / "task366.onnx"


def main() -> None:
    model = onnx.load(SRC)
    old = list(model.graph.node)
    assert old[0].op_type == "Conv" and old[0].output[0] == "f_colf2"
    assert old[1].op_type == "Cast" and old[1].output[0] == "f_gU3"
    assert old[21].op_type == "Slice" and old[21].output[0] == "f_A36"
    assert old[27].op_type == "Gather" and old[27].output[0] == "f_Brow45"
    assert old[28].op_type == "Gather" and old[28].output[0] == "f_Bhalf46"

    prefix = [
        helper.make_node(
            "Conv",
            ["input", "f_W01"],
            ["task366_vstrip_f"],
            pads=[0, 0, 0, -13],
        ),
        helper.make_node("Cast", ["task366_vstrip_f"], ["task366_vstrip"], to=2),
        helper.make_node(
            "Conv",
            ["input", "f_W01"],
            ["task366_htail_f"],
            pads=[0, -17, -15, 0],
        ),
        helper.make_node("Cast", ["task366_htail_f"], ["task366_htail"], to=2),
    ]

    # Nodes 2..20 do not depend on the removed full color grid.
    middle = list(old[2:21])
    crop_a = helper.make_node(
        "Slice",
        ["task366_vstrip", "f_fi33", "f_fi34", "f_fi35"],
        ["f_A36"],
    )
    # Nodes 22..26 produce the orientation-dependent row/column indices.
    offsets = list(old[22:27])
    compact_b = [
        helper.make_node(
            "Concat", ["f_A36", "task366_htail"], ["task366_hstrip"], axis=3
        ),
        helper.make_node(
            "Gather", ["task366_vstrip", "f_radd41"], ["task366_b_vertical"], axis=2
        ),
        helper.make_node(
            "Gather", ["task366_hstrip", "f_cidx44"], ["task366_b_horizontal"], axis=3
        ),
        helper.make_node(
            "Where",
            ["f_horiz123", "task366_b_horizontal", "task366_b_vertical"],
            ["f_Bhalf46"],
        ),
    ]

    del model.graph.node[:]
    model.graph.node.extend(prefix + middle + [crop_a] + offsets + compact_b + list(old[29:]))
    # The scorer charges every declared value_info entry, even when its producer
    # was deleted.  Drop the three stale full-grid intermediates explicitly.
    stale = {"f_colf2", "f_gU3", "f_Brow45"}
    kept_value_info = [item for item in model.graph.value_info if item.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_value_info)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
