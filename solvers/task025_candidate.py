#!/usr/bin/env python3
"""Avoid materializing task025's two FP32 gated color-count tensors."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v185_pool" / "task025.onnx"
OUTPUT = HERE / "task025_factor_active_counts.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes: list[onnx.NodeProto] = []

    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output == "v_line_color_counts":
            nodes.extend(
                [
                    helper.make_node(
                        "Cast", ["v_color_counts"], ["v_color16"],
                        to=TensorProto.FLOAT16,
                    ),
                    helper.make_node(
                        "Mul", ["v_color16", "v_active_color"],
                        ["v_line_color16"],
                    ),
                ]
            )
            continue
        if output == "h_line_color_counts":
            nodes.extend(
                [
                    helper.make_node(
                        "Cast", ["h_color_counts"], ["h_color16"],
                        to=TensorProto.FLOAT16,
                    ),
                    helper.make_node(
                        "Mul", ["h_color16", "h_active_color"],
                        ["h_line_color16"],
                    ),
                ]
            )
            continue
        if output in {"v_line_color16", "h_line_color16"}:
            continue
        if output == "signed_v_desc":
            nodes.append(
                helper.make_node(
                    "Einsum",
                    ["input", "signed_mask", "v_color_counts", "v_active_color_f32"],
                    ["signed_v_desc"],
                    equation="bcrw,bsw,bcs,bs->bsr",
                )
            )
            continue
        if output == "signed_h_desc":
            nodes.append(
                helper.make_node(
                    "Einsum",
                    ["input", "signed_mask", "h_color_counts", "h_active_color_f32"],
                    ["signed_h_desc"],
                    equation="bcrw,bsr,bcs,bs->bsw",
                )
            )
            continue
        nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
