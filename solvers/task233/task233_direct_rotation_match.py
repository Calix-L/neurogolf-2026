#!/usr/bin/env python3
"""Replace task233's dense 512-entry dynamic LUT with direct 20-way matching.

The LUT is ScatterElements(max) over five sources x four rotations and is then
gathered by every target 3x3 code.  Comparing each target code directly with
those same 20 rotation codes and ReduceMax'ing matching ranks is algebraically
identical, while avoiding both the 512-zero initializer and 512-byte LUT.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task233.onnx"
OUTPUT = Path(__file__).resolve().parent / "task233_direct_rotation_match.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []

    for node in model.graph.node:
        out = node.output[0] if node.output else ""

        # These values existed only to scatter the 20 code/rank pairs into a
        # dense 512-entry table.
        if out in {"rot_indices", "rot_indices_flat", "rank_color_flat", "rank_color_lut"}:
            continue

        if out == "hit_rank":
            rebuilt.extend([
                helper.make_node(
                    "Unsqueeze", ["target_code", "direct_axes45"], ["target_code_6d"]
                ),
                helper.make_node(
                    "Unsqueeze", ["rot_codes_i32", "direct_axes0123"], ["rot_codes_6d"]
                ),
                helper.make_node("Equal", ["target_code_6d", "rot_codes_6d"], ["rotation_match"]),
                helper.make_node(
                    "Unsqueeze",
                    ["rank_color_updates", "direct_axes0123"],
                    ["rank_color_updates_6d"],
                ),
                helper.make_node(
                    "Where",
                    ["rotation_match", "rank_color_updates_6d", "zero_u8"],
                    ["matching_ranks"],
                ),
                helper.make_node(
                    "ReduceMax",
                    ["matching_ranks", "direct_reduce_axes"],
                    ["hit_rank"],
                    keepdims=0,
                ),
            ])
            continue

        # Pad only has one channel, so its vectors can safely use H/W only.
        # Slice must retain N/C axes because it also selects the black channel.
        if out == "dynamic_pads":
            node.input[:] = ["direct_pad_zero2", "pad_h", "pad_w"]
        elif out == "grid30":
            node.input[:] = ["core", "dynamic_pads", "invalid_u8", "direct_spatial_axes"]
        elif out == "source_row_counts":
            # Gather accepts the already-live INT32 [0,1,2] offsets.
            node.input[1] = "offs3_i32"

        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray([4, 5], np.int64), "direct_axes45"),
        numpy_helper.from_array(np.asarray([0, 1, 2, 3], np.int64), "direct_axes0123"),
        numpy_helper.from_array(np.asarray([-2, -1], np.int64), "direct_reduce_axes"),
        numpy_helper.from_array(np.asarray([2, 3], np.int64), "direct_spatial_axes"),
        numpy_helper.from_array(np.zeros(2, np.int64), "direct_pad_zero2"),
    ])

    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    del model.graph.value_info[:]
    model.graph.value_info.extend([
        helper.make_tensor_value_info("black_crop", TensorProto.FLOAT, [1, 1, 3, 3]),
        helper.make_tensor_value_info("grid30", TensorProto.UINT8, [1, 1, 30, 30]),
    ])
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
