#!/usr/bin/env python3
"""Crop task178's row/column label Conv outputs before their casts."""

from pathlib import Path

import onnx
import numpy as np
from onnx import helper, numpy_helper, shape_inference


ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "tmp_v209_pool" / "task178.onnx"
OUT = Path(__file__).resolve().parent / "task178_conv_crop.onnx"


def set_pads(node: onnx.NodeProto, pads: list[int]) -> None:
    kept = [attr for attr in node.attribute if attr.name != "pads"]
    del node.attribute[:]
    node.attribute.extend(kept)
    node.attribute.append(helper.make_attribute("pads", pads))


def main() -> None:
    model = onnx.load(BASE)

    nodes = []
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out == "row0_labels_wide":
            set_pads(node, [0, 1, 0, -8])
        elif out == "col0_labels_wide":
            set_pads(node, [1, 0, -8, 0])
        elif out in {"row0_labels_4d", "col0_labels_4d"}:
            node.input[1] = "start1"
            node.input[2] = "end14"
        nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([14], dtype=np.int64), "end14")
    )

    del model.graph.value_info[:]
    model.producer_name = "codex-task178-conv-crop"
    model = shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
