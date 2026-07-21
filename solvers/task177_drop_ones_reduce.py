#!/usr/bin/env python3
"""Drop task177's redundant all-ones Einsum reduction vector."""

from pathlib import Path

import onnx


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v207_pool" / "task177.onnx"
OUTPUT = Path(__file__).resolve().parent / "task177_drop_ones_reduce.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    for node, equation in zip(graph.node[:2], ("nkbd,k->nb", "nkbd,k->nd")):
        assert node.op_type == "Einsum" and node.input[-1] == "row_reduce"
        del node.input[-1]
        attr = next(a for a in node.attribute if a.name == "equation")
        attr.s = equation.encode()
    for item in list(graph.initializer):
        if item.name == "row_reduce":
            graph.initializer.remove(item)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
