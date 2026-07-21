#!/usr/bin/env python3
"""Make task233's red-box pipeline use its exact dynamic extent."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v121_final" / "task233.onnx"
OUTPUT = Path(__file__).resolve().parent / "task233_dynamic_crop.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    by_output = {out: node for node in nodes for out in node.output}

    # The source crops a fixed 20x20 region and masks everything outside the
    # detected red rectangle.  Crop exactly [brow:erow+1, bcol:ecol+1].
    by_output["crop_erow"].input[:] = ["erow", "one_i"]
    by_output["crop_ecol"].input[:] = ["ecol", "one_i"]

    remove = {
        "tall_m2", "wide_m2", "target_valid_rows", "target_valid_cols",
        "target_valid", "valid_hit_rank", "valid_rows", "valid_cols",
        "valid_box", "core",
    }
    nodes = [node for node in nodes if not any(out in remove for out in node.output)]
    for node in nodes:
        node.input[:] = ["hit_rank" if name == "valid_hit_rank" else name for name in node.input]

    # The exact crop makes paint_or_red the complete output rectangle.  Rename
    # it to core so the final Pad/Equal tail remains unchanged.
    paint_or_red = by_output["paint_or_red"]
    paint_or_red.output[0] = "core"
    for node in nodes:
        node.input[:] = ["core" if name == "paint_or_red" else name for name in node.input]

    pad_index = next(index for index, node in enumerate(nodes)
                     if node.output and node.output[0] == "grid30")
    nodes[pad_index:pad_index] = [
        helper.make_node("Sub", ["thirty_i", "tall"], ["pad_h"], name="pad_h"),
        helper.make_node("Sub", ["thirty_i", "wide"], ["pad_w"], name="pad_w"),
        helper.make_node(
            "Concat", ["zero6_i", "pad_h", "pad_w"], ["dynamic_pads"],
            name="dynamic_pads", axis=0,
        ),
    ]
    by_output["grid30"].input[1] = "dynamic_pads"

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([30], np.int64), "thirty_i"),
        numpy_helper.from_array(np.zeros(6, np.int64), "zero6_i"),
    ])
    used = {name for node in model.graph.node for name in node.input}
    kept = [initializer for initializer in model.graph.initializer
            if initializer.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    # Dynamic Slice dimensions are data-dependent.  The scorer accepts a
    # concrete lower-bound declaration and replaces it with actual dimensions
    # from the ORT profile, as it does for other dynamic-golf models.
    del model.graph.value_info[:]
    model.graph.value_info.extend([
        helper.make_tensor_value_info(
            "black_crop", TensorProto.FLOAT, [1, 1, 3, 3]
        ),
        helper.make_tensor_value_info(
            "grid30", TensorProto.UINT8, [1, 1, 30, 30]
        ),
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
