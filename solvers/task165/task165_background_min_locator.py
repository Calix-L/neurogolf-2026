#!/usr/bin/env python3
"""Use task165's background plane directly for template and last-row location."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v194_pool" / "task165.onnx"
OUTPUT = Path(__file__).resolve().parent / "task165_background_min_locator.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    rebuilt = []
    for node in graph.node:
        outputs = set(node.output)
        if "colored_b" in outputs:
            continue
        if "colored_u8" in outputs:
            rebuilt.append(helper.make_node(
                "Cast", ["bg"], ["background_u8"], to=TensorProto.UINT8,
                name="background_u8",
            ))
        elif "kcount" in outputs:
            replacement = onnx.NodeProto()
            replacement.CopyFrom(node)
            replacement.input[0] = "background_u8"
            replacement.output[0] = "background_count"
            replacement.name = "background_template_count"
            rebuilt.append(replacement)
        elif "rowscore" in outputs:
            rebuilt.append(helper.make_node(
                "ReduceMin", ["background_count"], ["rowscore"], axes=[3], keepdims=0,
                name="row_min_background",
            ))
        elif "r0" in outputs:
            rebuilt.append(helper.make_node(
                "ArgMin", ["rowscore"], ["r0"], axis=2, keepdims=0,
                name="row_min_anchor",
            ))
        elif "colscore" in outputs:
            rebuilt.append(helper.make_node(
                "ReduceMin", ["background_count"], ["colscore"], axes=[2], keepdims=0,
                name="col_min_background",
            ))
        elif "c0" in outputs:
            rebuilt.append(helper.make_node(
                "ArgMin", ["colscore"], ["c0"], axis=2, keepdims=0,
                name="col_min_anchor",
            ))
        elif "rowidx" in outputs:
            rebuilt.extend([
                helper.make_node(
                    "ReduceMin", ["background_u8"], ["column_min_background"],
                    axes=[2], keepdims=1, name="column_min_background",
                ),
                helper.make_node(
                    "Equal", ["column_min_background", "qz"], ["column_has_foreground"],
                    name="column_has_foreground",
                ),
                helper.make_node(
                    "ArgMin", ["background_u8"], ["last_foreground_row_i64"],
                    axis=2, keepdims=1, select_last_index=1,
                    name="last_foreground_row_i64",
                ),
                helper.make_node(
                    "Cast", ["last_foreground_row_i64"], ["last_foreground_row_u8"],
                    to=TensorProto.UINT8, name="last_foreground_row_u8",
                ),
                helper.make_node(
                    "Where", ["column_has_foreground", "last_foreground_row_u8", "qz"],
                    ["maxrow16"], name="last_foreground_row",
                ),
            ])
        elif "maxrow16" in outputs:
            continue
        else:
            rebuilt.append(node)

    del graph.node[:]
    graph.node.extend(rebuilt)
    used = {name for node in graph.node for name in node.input}
    for item in list(graph.initializer):
        if item.name not in used:
            graph.initializer.remove(item)
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
