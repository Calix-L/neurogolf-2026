#!/usr/bin/env python3
"""Pack task096 radius/corner geometry and render through one lookup."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v142_task101" / "task096.onnx"
OUTPUT = Path(__file__).resolve().parent / "task096_packed_lookup.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    arrays = {x.name: numpy_helper.to_array(x) for x in model.graph.initializer}
    packed = arrays["radius_big"].astype(np.int32) * 8 + arrays["corner_big"].astype(np.int32) - 1

    skip = {
        "radius_i32", "corner_depth_u8", "box_limit_i32", "in_box",
        "length_grid", "stroke_active", "color_grid_fg", "color_grid_in_box",
        "code_pre_i32", "length_u8", "row_radius_num", "maxd_1d", "s4_r11",
        "length_seed", "bg_idx_u8",
    }
    rebuilt = []
    for node in model.graph.node:
        out = node.output[0]
        if out in skip:
            continue
        if out == "row_span_plus_length":
            rebuilt.append(helper.make_node(
                "Add", ["row_span_minus_one", "row_length"], ["row_radius_base"]
            ))
        elif out == "row_radius_num_plus_one":
            rebuilt.append(helper.make_node(
                "Sub", ["row_radius_base", "row_short_offset"], ["row_radius_num"]
            ))
        elif out == "ambiguous_s4_radius_num":
            rebuilt.extend([
                helper.make_node("Add", ["col_span_minus_one", "eleven_u8"], ["s4_base"]),
                helper.make_node("Sub", ["s4_base", "s4_m11"], ["ambiguous_s4_radius_num"]),
            ])
        elif out == "code_i32":
            rebuilt.append(helper.make_node(
                "Where", ["present_bool", "code_pre", "zero_u8"], ["code_u8"]
            ))
        elif out == "radius_raw":
            rebuilt.append(helper.make_node("Div", ["code_u8", "eight_u8"], ["radius_raw_u8"]))
        elif out == "maxd":
            rebuilt.extend([
                helper.make_node("ReduceMax", ["radius_raw_u8"], ["maxd_u8"], keepdims=0),
                helper.make_node("Cast", ["maxd_u8"], ["maxd"], to=onnx.TensorProto.INT32),
            ])
        elif out == "starts2":
            rebuilt.append(helper.make_node("Sub", ["five_vec", "maxd"], ["starts2"]))
        elif out == "ends2":
            rebuilt.extend([
                node,
                helper.make_node("Slice", ["packed_big", "starts2", "ends2"], ["packed_grid"]),
            ])
        elif out == "radius_idx":
            rebuilt.append(helper.make_node("Cast", ["radius_raw_u8"], ["radius_idx"],
                                            to=onnx.TensorProto.INT32))
        elif out == "length_i32":
            rebuilt.append(helper.make_node("Mod", ["code_u8", "eight_u8"], ["length_u8"]))
        elif out == "length_by_radius":
            node.input[0] = "zero_color_by_radius_u8"
            node.attribute.extend([helper.make_attribute("reduction", "max")])
            rebuilt.append(node)
        elif out == "center_color_vec":
            rebuilt.extend([
                node,
                helper.make_node("Cast", ["bg_idx_i64"], ["bg_idx_u8"],
                                 to=onnx.TensorProto.UINT8),
                helper.make_node("Cast", ["center_present_u8"], ["center_present_bool"],
                                 to=onnx.TensorProto.BOOL),
                helper.make_node("Where", ["center_present_bool", "center_color_vec", "bg_idx_u8"],
                                 ["center_color_effective"]),
            ])
        elif out == "color_seed":
            node.input[2] = "center_color_effective"
            rebuilt.append(node)
        elif out == "color_by_radius":
            node.attribute.extend([helper.make_attribute("reduction", "max")])
            rebuilt.append(node)
        elif out == "color_grid":
            rebuilt.extend([
                helper.make_node("Unsqueeze", ["length_by_radius", "slice_axis_1_i64"],
                                 ["length_column"]),
                helper.make_node("Less", ["depths_0_7", "length_column"], ["lookup_active"]),
                helper.make_node("Unsqueeze", ["color_by_radius", "slice_axis_1_i64"],
                                 ["color_column"]),
                helper.make_node("LessOrEqual", ["depths_0_7", "maxd_u8"], ["radius_valid"]),
                helper.make_node("Where", ["radius_valid", "bg_idx_u8", "ten_u8"],
                                 ["radius_default"]),
                helper.make_node("Unsqueeze", ["radius_default", "slice_axis_1_i64"],
                                 ["default_column"]),
                helper.make_node("Where", ["lookup_active", "color_column", "default_column"],
                                 ["lookup_2d"]),
                helper.make_node("Reshape", ["lookup_2d", "lookup_shape"], ["lookup_flat"]),
                helper.make_node("Gather", ["lookup_flat", "packed_grid"], ["color_grid"]),
            ])
        else:
            rebuilt.append(node)
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    keep = [x for x in model.graph.initializer
            if x.name not in {"radius_big", "corner_big", "zero_color_by_radius_u8"}]
    del model.graph.initializer[:]
    model.graph.initializer.extend(keep)
    model.graph.initializer.extend([
        numpy_helper.from_array(packed, "packed_big"),
        numpy_helper.from_array(np.arange(8, dtype=np.uint8), "depths_0_7"),
        numpy_helper.from_array(np.array([1, 0, 0, 0, 0, 0, 0, 0], np.uint8),
                                "zero_color_by_radius_u8"),
        numpy_helper.from_array(np.array([64], np.int64), "lookup_shape"),
    ])

    used = {name for node in model.graph.node for name in node.input if name}
    live = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(live)
    model.opset_import[0].version = max(model.opset_import[0].version, 16)

    stale = skip | {"color_grid", "starts2", "ends2", "code_i32", "radius_raw", "maxd",
                    "radius_idx", "length_i32"}
    kept_vi = [x for x in model.graph.value_info if x.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    for value in model.graph.value_info:
        if value.name == "packed_grid":
            del value.type.tensor_type.shape.dim[:]
            for size in (11, 11):
                value.type.tensor_type.shape.dim.add().dim_value = size
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
