#!/usr/bin/env python3
"""Factor task256's 13x13 inside mask into row/column Where broadcasts."""

from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v202_pool" / "task256.onnx"
OUT = Path(__file__).resolve().parent / "task256_factored_inside.onnx"


def main() -> None:
    model = onnx.load(SRC)
    nodes = []
    for node in model.graph.node:
        if node.output and node.output[0] == "inside":
            # A 1x13 row produces the zero/sentinel column background first.
            nodes.append(helper.make_node(
                "Where", ["colvalid", "zU", "s255"], ["inner_col"]
            ))
        elif node.output and node.output[0] == "inner":
            # Broadcasting the 13x1 row validity expands only this final map.
            nodes.append(helper.make_node(
                "Where", ["rowvalid", "inner_col", "s255"], ["inner"]
            ))
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    values = [vi for vi in model.graph.value_info if vi.name != "inside"]
    del model.graph.value_info[:]
    model.graph.value_info.extend(values)
    onnx.checker.check_model(model, full_check=True)
    onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
