#!/usr/bin/env python3
from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v256_exact_rolling" / "task137.onnx"
OUT = Path(__file__).with_name("task137_factor_output.onnx")


def main() -> None:
    model = onnx.load(SRC)
    nodes = list(model.graph.node)
    assert nodes[-2].op_type == "Where" and list(nodes[-2].output) == ["color_plane"]
    assert nodes[-1].op_type == "Equal" and list(nodes[-1].input) == ["color_plane", "levels_u8"]

    del model.graph.node[-2:]
    model.graph.node.extend(
        [
            helper.make_node("Equal", ["A_col", "levels_u8"], ["A_equal"]),
            helper.make_node("Equal", ["B_row", "levels_u8"], ["B_equal"]),
            helper.make_node("Where", ["ge", "A_equal", "B_equal"], ["output"]),
        ]
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
