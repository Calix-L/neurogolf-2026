#!/usr/bin/env python3
"""Replace task324's 39x39 X convolution with two exact diagonal stages."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v144_task096" / "task324.onnx"
OUTPUT = Path(__file__).resolve().parent / "task324_two_stage_diagonals.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []
    for node in model.graph.node:
        if node.output[0] != "line_score":
            rebuilt.append(node)
            continue
        common = ["one_f32", "zero_u8"]
        rebuilt.extend([
            helper.make_node(
                "QLinearConv",
                ["dot_u8", *common, "diag_stage1", *common, *common],
                ["diag_pair"],
                pads=[4, 4, 4, 4],
            ),
            helper.make_node(
                "QLinearConv",
                ["diag_pair", *common, "diag_stage2", *common, *common],
                ["line_score"],
                dilations=[5, 5],
                pads=[15, 15, 15, 15],
            ),
        ])
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    keep = [x for x in model.graph.initializer if x.name != "x_kernel"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)
    w1 = np.zeros((2, 1, 9, 9), np.uint8)
    w2 = np.zeros((1, 2, 7, 7), np.uint8)
    q1 = np.arange(9)
    q2 = np.arange(7)
    w1[0, 0, q1, q1] = 1
    w1[1, 0, q1, 8 - q1] = 1
    w2[0, 0, q2, q2] = 1
    w2[0, 1, q2, 6 - q2] = 1
    model.graph.initializer.extend([
        numpy_helper.from_array(w1, "diag_stage1"),
        numpy_helper.from_array(w2, "diag_stage2"),
    ])
    stale = {"line_score"}
    kept_vi = [x for x in model.graph.value_info if x.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
