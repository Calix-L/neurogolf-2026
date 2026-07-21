#!/usr/bin/env python3
"""Orient task379's 20-cell construction before its grid broadcast.

The baseline broadcasts a vertical 20-cell construction to a canonical 20x20
grid, materializes its full transpose, then selects one of the two grids.  This
rewrite finishes the label arithmetic while it is still a 20-cell vector,
selects vertical/horizontal vectors, and broadcasts only once.
"""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v221_pool" / "task379.onnx"
OUT = ROOT / "tmp_oriented_axis_v221_task379" / "task379.onnx"


def main() -> None:
    model = onnx.load(SRC)
    old = list(model.graph.node)
    assert old[9].op_type == "Cast" and old[9].output[0] == "xpose"
    assert old[46].output[0] == "canon_h" and old[47].output[0] == "canon_w"
    assert old[54].op_type == "Transpose" and old[55].op_type == "Where"

    middle = []
    for index, original in enumerate(old[:52]):
        if index in (46, 47):
            continue
        node = onnx.NodeProto()
        node.CopyFrom(original)
        if index == 48:
            node.input[:] = ["height" if name == "canon_h" else name for name in node.input]
        elif index == 50:
            node.input[:] = ["width" if name == "canon_w" else name for name in node.input]
        middle.append(node)

    compact_tail = [
        helper.make_node(
            "Max", ["gate8", "lab_path", "line2"], ["core_gate"]
        ),
        helper.make_node("Sub", ["core_gate", "cent8"], ["core_vertical"]),
        helper.make_node(
            "Transpose", ["core_vertical"], ["core_horizontal"], perm=[0, 1, 3, 2]
        ),
        helper.make_node(
            "Where", ["xpose", "u0", "core_vertical"], ["raw_vertical"]
        ),
        helper.make_node(
            "Where", ["xpose", "core_horizontal", "u0"], ["raw_horizontal"]
        ),
        helper.make_node(
            "Max",
            ["raw_vertical", "raw_horizontal", "r_mask", "c_mask"],
            ["lab_raw"],
        ),
    ]

    del model.graph.node[:]
    model.graph.node.extend(middle + compact_tail + list(old[56:]))

    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
