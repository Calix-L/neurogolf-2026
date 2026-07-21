#!/usr/bin/env python3
"""Encode task145 canvas suffix masks directly as UINT8 color codes."""

from pathlib import Path
import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v168_task148_concat_cast" / "task145.onnx"
TARGET = HERE / "task145_suffix_code.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    for stem in ("row", "col"):
        any_name = f"{stem}_any"
        any_u8 = f"{stem}_any_u8"
        inside_u8 = f"{stem}_inside_u8"
        inside_bool = f"{stem}_inside"
        color = f"_mf_color1_w{1 if stem == 'row' else 2}"

        cast_any = next(node for node in graph.node if any_u8 in node.output)
        cast_at = list(graph.node).index(cast_any)
        graph.node.remove(cast_any)
        graph.node.insert(
            cast_at,
            helper.make_node(
                "Where", [any_name, "ten_u8", "zero_u8"], [any_u8],
                name=f"{stem}_active_code",
            ),
        )
        cast_inside = next(node for node in graph.node if inside_bool in node.output)
        paint_outside = next(node for node in graph.node if color in node.output)
        paint_at = list(graph.node).index(paint_outside)
        graph.node.remove(cast_inside)
        graph.node.remove(paint_outside)
        graph.node.insert(
            paint_at - 1,
            helper.make_node(
                "Sub", ["ten_u8", inside_u8], [color],
                name=f"{stem}_outside_code",
            ),
        )

    used = {name for node in graph.node for name in node.input if name}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, TARGET)
    print(TARGET)


if __name__ == "__main__":
    main()
