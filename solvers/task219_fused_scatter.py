#!/usr/bin/env python3
"""Fuse task219's associative max-ScatterND canvas chain."""

from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v204_pool" / "task219.onnx"
OUTPUT = Path(__file__).with_name("task219_fused_max_scatter.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph

    scatter_nodes = [node for node in graph.node if node.op_type == "ScatterND"]
    assert len(scatter_nodes) == 5
    for node in scatter_nodes:
        reduction = next(attr for attr in node.attribute if attr.name == "reduction")
        assert onnx.helper.get_attribute_value(reduction) == b"max"

    index_inputs = [node.input[1] for node in scatter_nodes]
    update_inputs = [node.input[2] for node in scatter_nodes]
    scatter_ids = {id(node) for node in scatter_nodes}

    rebuilt = []
    for node in graph.node:
        if id(node) in scatter_ids:
            continue
        # Insert the fused operation immediately before the final Pad, after
        # every one of the five independent index/update producers is live.
        if node.op_type == "Pad" and node.input[0] == "colour15":
            rebuilt.extend(
                [
                    helper.make_node("Concat", index_inputs, ["all_scatter_indices"], axis=0),
                    helper.make_node("Concat", update_inputs, ["all_scatter_updates"], axis=0),
                    helper.make_node(
                        "ScatterND",
                        ["cyan8_c", "all_scatter_indices", "all_scatter_updates"],
                        ["colour15"],
                        reduction="max",
                    ),
                ]
            )
        rebuilt.append(node)

    del graph.node[:]
    graph.node.extend(rebuilt)
    removed_outputs = {node.output[0] for node in scatter_nodes[:-1]}
    retained_vi = [vi for vi in graph.value_info if vi.name not in removed_outputs]
    del graph.value_info[:]
    graph.value_info.extend(retained_vi)
    graph.value_info.extend(
        [
            helper.make_tensor_value_info("all_scatter_indices", TensorProto.INT64, [15, 1]),
            helper.make_tensor_value_info("all_scatter_updates", TensorProto.UINT8, [15, 10]),
        ]
    )
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
