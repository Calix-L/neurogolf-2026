#!/usr/bin/env python3
"""Compact task303 by OR-ing the positive row/column line flags directly."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent / "task303_direct_or.onnx"


def main() -> None:
    source = onnx.load(ROOT / "tmp_v251_exact_rolling" / "task303.onnx")
    initializers = {item.name: item for item in source.graph.initializer}

    nodes = [
        helper.make_node(
            "Einsum", ["input", "coef_c"], ["row_score"],
            equation="bchw,c->hb",
        ),
        helper.make_node(
            "Einsum", ["input", "coef_c"], ["col_score"],
            equation="bchw,c->bw",
        ),
        helper.make_node("Greater", ["row_score", "zero_f"], ["row_line"]),
        helper.make_node("Greater", ["col_score", "zero_f"], ["col_line"]),
        helper.make_node("Or", ["row_line", "col_line"], ["line_mask"]),
        helper.make_node("Where", ["line_mask", "red_onehot", "input"], ["output"]),
    ]
    graph = helper.make_graph(
        nodes,
        "task303_direct_or",
        [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
        [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
        [initializers[name] for name in ("coef_c", "zero_f", "red_onehot")],
    )
    model = helper.make_model(
        graph,
        opset_imports=[helper.make_opsetid("", 18)],
        ir_version=source.ir_version,
    )
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
