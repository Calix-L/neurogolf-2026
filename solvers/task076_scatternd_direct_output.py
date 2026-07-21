#!/usr/bin/env python3
"""Replace task076's color-map renderer with sparse ScatterND into the input.

The accepted v165 graph first renders a 15x15 UINT8 color map, pads it to
30x30, and compares it with a color-channel iota.  The ARC rule only adds the
hidden blue/green cells to otherwise blank locations, so the one-hot input is
already the correct base.  ScatterND can write the at-most 15 new one-hot
values directly and name its result ``output``; scorer memory therefore does
not charge a dense renderer intermediate.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v165_task191_saturated" / "task076.onnx"
OUTPUT = Path(__file__).resolve().parent / "task076_scatternd_direct_output.onnx"


def main() -> None:
    model = onnx.load(SOURCE)

    # Keep the semantic solver through hidden_update_code.  Everything after
    # that is the old dense color-map renderer.
    kept = []
    for node in model.graph.node:
        kept.append(node)
        if node.output and node.output[0] == "hidden_update_code":
            break

    axis2 = "direct_axis2"
    axes23 = "direct_axes23"
    shape304 = "direct_shape304"
    shape30 = "direct_shape30"
    safe_coord = "direct_safe_coord"
    one_u8 = "direct_one_u8"
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array([2], dtype=np.int64), axis2),
        numpy_helper.from_array(np.array([2, 3], dtype=np.int64), axes23),
        numpy_helper.from_array(np.array([30, 4], dtype=np.int64), shape304),
        numpy_helper.from_array(np.array([30], dtype=np.int64), shape30),
        numpy_helper.from_array(np.array(1, dtype=np.uint8), one_u8),
        # Canvas dimensions are at most 15x15, so (channel=0,row=29,col=29)
        # is a guaranteed-zero cell used by inactive padded updates.
        numpy_helper.from_array(np.array([0, 0, 29, 29], dtype=np.uint8), safe_coord),
    ])

    kept.extend([
        helper.make_node("Mul", ["hidden_update_code", "zero_u8"], ["direct_batch_zero"]),
        # board_code is deliberately permuted by the compact Conv encoder:
        # actual blue channel 1 has code 0; actual green channel 3 has code 1.
        helper.make_node("Equal", ["hidden_update_code", "zero_u8"], ["direct_is_blue"]),
        helper.make_node(
            "Where", ["direct_is_blue", one_u8, "three_u8"], ["direct_output_channel"]
        ),
        helper.make_node("Cast", ["selected_board_rows"], ["direct_rows_u8"], to=TensorProto.UINT8),
        helper.make_node("Cast", ["selected_board_cols"], ["direct_cols_u8"], to=TensorProto.UINT8),
        helper.make_node("Unsqueeze", ["direct_batch_zero", axis2], ["direct_batch_3d"]),
        helper.make_node("Unsqueeze", ["direct_output_channel", axis2], ["direct_color_3d"]),
        helper.make_node("Unsqueeze", ["direct_rows_u8", axis2], ["direct_rows_3d"]),
        helper.make_node("Unsqueeze", ["direct_cols_u8", axis2], ["direct_cols_3d"]),
        helper.make_node(
            "Concat",
            ["direct_batch_3d", "direct_color_3d", "direct_rows_3d", "direct_cols_3d"],
            ["direct_active_coords"],
            axis=2,
        ),
        # Each added color also replaces the background-channel 1 with 0.
        helper.make_node(
            "Concat",
            ["direct_batch_3d", "direct_batch_3d", "direct_rows_3d", "direct_cols_3d"],
            ["direct_background_coords"],
            axis=2,
        ),
        helper.make_node("Unsqueeze", ["direct_background_coords", axis2], ["direct_bg_coords_4d"]),
        helper.make_node("Unsqueeze", ["direct_active_coords", axis2], ["direct_color_coords_4d"]),
        helper.make_node(
            "Concat",
            ["direct_bg_coords_4d", "direct_color_coords_4d"],
            ["direct_coord_pairs"],
            axis=2,
        ),
        helper.make_node("Unsqueeze", ["selected_hidden", axes23], ["direct_active_4d"]),
        helper.make_node(
            "Where", ["direct_active_4d", "direct_coord_pairs", safe_coord], ["direct_coords"]
        ),
        helper.make_node("Reshape", ["direct_coords", shape304], ["direct_coords_flat_u8"]),
        helper.make_node("Cast", ["direct_coords_flat_u8"], ["direct_coords_i64"], to=TensorProto.INT64),
        helper.make_node("Cast", ["direct_batch_zero"], ["direct_bg_updates_2d"], to=TensorProto.FLOAT),
        helper.make_node("Cast", ["selected_hidden"], ["direct_color_updates_2d"], to=TensorProto.FLOAT),
        helper.make_node("Unsqueeze", ["direct_bg_updates_2d", axis2], ["direct_bg_updates_3d"]),
        helper.make_node("Unsqueeze", ["direct_color_updates_2d", axis2], ["direct_color_updates_3d"]),
        helper.make_node(
            "Concat",
            ["direct_bg_updates_3d", "direct_color_updates_3d"],
            ["direct_update_pairs"],
            axis=2,
        ),
        helper.make_node("Reshape", ["direct_update_pairs", shape30], ["direct_updates"]),
        helper.make_node("ScatterND", ["input", "direct_coords_i64", "direct_updates"], ["output"]),
    ])

    del model.graph.node[:]
    model.graph.node.extend(kept)

    # The old renderer returned BOOL. ScatterND returns FLOAT like the input;
    # the competition verifier thresholds output at >0 exactly as before.
    model.graph.output[0].type.tensor_type.elem_type = TensorProto.FLOAT

    # Drop renderer-only constants so they do not count as parameters.
    used = {name for node in model.graph.node for name in node.input if name}
    live_initializers = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(live_initializers)

    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
