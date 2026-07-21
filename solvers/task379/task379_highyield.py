#!/usr/bin/env python3
"""Select scalar guide extrema instead of a full directional score vector.

The guide extrema are scalars, so find them on both 30-vectors and select the
scalars instead of selecting a 30-vector first.
"""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v250_exact_rolling" / "task379.onnx"
OUT = Path(__file__).with_name("task379.onnx")


def argmax(inp: str, out: str, last: int):
    return helper.make_node(
        "ArgMax", [inp], [out], name=out, axis=1, keepdims=1,
        select_last_index=last,
    )


def main() -> None:
    model = onnx.load(SRC)
    old = list(model.graph.node)

    assert old[10].op_type == "Where" and old[10].output[0] == "line_score"
    assert old[12].op_type == "ArgMax" and old[12].output[0] == "lmini"
    assert old[15].op_type == "ArgMax" and old[15].output[0] == "lmaxi"
    nodes = []
    for index, node in enumerate(old):
        if index in (10, 12, 15):
            if index == 12:
                nodes.extend([
                    argmax("rs", "lmini_rs", 0),
                    argmax("cs", "lmini_cs", 0),
                    helper.make_node(
                        "Where", ["xpose", "lmini_cs", "lmini_rs"],
                        ["lmini"], name="lmini",
                    ),
                ])
            elif index == 15:
                nodes.extend([
                    argmax("rs", "lmaxi_rs", 1),
                    argmax("cs", "lmaxi_cs", 1),
                    helper.make_node(
                        "Where", ["xpose", "lmaxi_cs", "lmaxi_rs"],
                        ["lmaxi"], name="lmaxi",
                    ),
                ])
            continue
        copied = onnx.NodeProto()
        copied.CopyFrom(node)
        nodes.append(copied)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # The rolling model carries inferred value_info.  Drop entries belonging to
    # the removed tensors; otherwise the official scorer still charges them.
    live_outputs = {name for node in nodes for name in node.output}
    kept_vi = [vi for vi in model.graph.value_info if vi.name in live_outputs]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
