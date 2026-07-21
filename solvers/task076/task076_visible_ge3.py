#!/usr/bin/env python3
"""Use the legal task076 palette to collapse the visible-color interval test.

ARC-GEN task 36d67576 only emits colors 0..4.  The compact board-code map is
blue=0, green=1, black=2, red=3, yellow=4, so ``board_code > 2`` is exactly
the old ``(board_code > 2) & (board_code < 5)`` visible mask.
"""

from pathlib import Path

import onnx
import numpy as np
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v277_exact_rolling" / "task076.onnx"
OUTPUT = Path(__file__).with_name("task076_visible_ge3_safe.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    # Give padding its own code below the visible threshold: blue=0, green=1,
    # black=2, padding=3, red=4, yellow=5.  Thus one Greater is the complete
    # visible mask while the renderer can still suppress padding.
    for item in model.graph.initializer:
        if item.name == "board_bias":
            item.CopyFrom(numpy_helper.from_array(np.array([3.0], np.float32), item.name))
        elif item.name == "color15_kernel__cropped_0":
            weights = np.zeros((1, 10, 1, 1), np.float32)
            weights[0, :5, 0, 0] = [-1, -3, 1, -2, 2]
            item.CopyFrom(numpy_helper.from_array(weights, item.name))
        elif item.name == "iota_u8":
            codes = np.array([2, 0, 4, 1, 5, 99, 6, 7, 8, 9], np.uint8).reshape(1, 10, 1, 1)
            item.CopyFrom(numpy_helper.from_array(codes, item.name))
    model.graph.initializer.append(numpy_helper.from_array(np.array(3, np.uint8), "visible_cut_u8"))
    removed = {"visible_high", "all_mask"}
    nodes = []
    for node in model.graph.node:
        if node.output and node.output[0] in removed:
            continue
        if node.output and node.output[0] == "visible_low":
            node.input[1] = "visible_cut_u8"
        if (node.op_type == "Equal" and node.output and
                node.output[0] in {"input_ch2", "source_red_mask", "target_red_flat_bool"}):
            # Red is code 4, so compare against a dedicated scalar.
            node.input[1] = "red_code_u8"
        node.input[:] = ["visible_low" if name == "all_mask" else name for name in node.input]
        nodes.append(node)
    model.graph.initializer.append(numpy_helper.from_array(np.array(4, np.uint8), "red_code_u8"))
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    used = {name for node in nodes for name in node.input if name}
    initializers = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(initializers)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
