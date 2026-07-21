#!/usr/bin/env python3
"""Encode task158 non-background occupancy through QLinear zero points."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


HERE = Path(__file__).resolve().parent


def main():
    model = onnx.load(HERE / "task158_tail_anchor_fold.onnx")
    graph = model.graph

    removed = {"nonbg_values", "nonbg_u8"}
    for node in list(graph.node):
        if any(name in removed for name in node.output):
            graph.node.remove(node)

    bg_node = next(node for node in graph.node if "bg_bool" in node.output)
    insert_at = list(graph.node).index(bg_node) + 1
    graph.node.insert(
        insert_at,
        helper.make_node(
            "Cast", ["bg_bool"], ["bgmask_u8"], to=TensorProto.UINT8,
            name="background_mask_u8",
        ),
    )

    diag = next(node for node in graph.node if "diag_nb2" in node.output)
    diag.input[0] = "bgmask_u8"
    diag.input[2] = "one_u8"
    weight = next(initializer for initializer in graph.initializer
                  if initializer.name == "w_diag_both")
    values = -numpy_helper.to_array(weight)
    index = list(graph.initializer).index(weight)
    del graph.initializer[index]
    graph.initializer.insert(index, numpy_helper.from_array(values.astype(np.int8), "w_diag_both"))

    del graph.value_info[:]
    graph.value_info.append(
        helper.make_tensor_value_info("_fold_patch", TensorProto.UINT8, [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / "task158_exact_inverted_nonbg.onnx"
    onnx.save(model, target)
    print(target)


if __name__ == "__main__":
    main()
