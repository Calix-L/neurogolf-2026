#!/usr/bin/env python3
"""Compact task233 red-box localization with direct red-channel Einsums."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


DIR = Path(__file__).resolve().parent
SOURCE = DIR / "task233_dynamic_crop.onnx"
OUTPUT = DIR / "task233_dynamic_crop_einsum.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    replacement = []
    for node in old:
        output = node.output[0] if node.output else ""
        if output == "red_row_sum":
            replacement.append(helper.make_node(
                "Einsum", ["input", "red_selector"], ["red_row_sum"],
                name="red_row_sum", equation="nchw,c->nh",
            ))
        elif output == "red_col_sum":
            replacement.append(helper.make_node(
                "Einsum", ["input", "red_selector"], ["red_col_sum"],
                name="red_col_sum", equation="nchw,c->nw",
            ))
        elif output in {"source_row_correction4_u8", "source_col_correction4_u8"}:
            node.input[0] = "zero30_u8"
            kept_attrs = [attr for attr in node.attribute if attr.name != "axis"]
            del node.attribute[:]
            node.attribute.extend(kept_attrs + [helper.make_attribute("axis", 0)])
            replacement.append(node)
        elif output in {"brow4", "bcol4", "erow4", "ecol4"}:
            names = {"brow4": "brow", "bcol4": "bcol", "erow4": "erow", "ecol4": "ecol"}
            node.output[0] = names[output]
            kept_attrs = [attr for attr in node.attribute if attr.name != "axis"]
            del node.attribute[:]
            node.attribute.extend(kept_attrs + [helper.make_attribute("axis", 1)])
            replacement.append(node)
        elif output in {"brow", "bcol", "erow", "ecol"} and node.op_type == "Reshape":
            continue
        else:
            replacement.append(node)

    del model.graph.node[:]
    model.graph.node.extend(replacement)
    selector = np.zeros(10, np.float32)
    selector[2] = 1
    model.graph.initializer.extend([
        numpy_helper.from_array(selector, "red_selector"),
        numpy_helper.from_array(np.zeros(30, np.uint8), "zero30_u8"),
    ])
    for initializer in model.graph.initializer:
        if initializer.name in {"shape_row15", "shape_col15"}:
            initializer.CopyFrom(
                numpy_helper.from_array(np.asarray([15], np.int64), initializer.name)
            )
    used = {name for node in model.graph.node for name in node.input}
    kept = [initializer for initializer in model.graph.initializer if initializer.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    del model.graph.value_info[:]
    model.graph.value_info.extend([
        helper.make_tensor_value_info("black_crop", TensorProto.FLOAT, [1, 1, 3, 3]),
        helper.make_tensor_value_info("grid30", TensorProto.UINT8, [1, 1, 30, 30]),
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
