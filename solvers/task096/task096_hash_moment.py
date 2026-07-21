#!/usr/bin/env python3
"""Replace task096's dense column projection with two color moments."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v282_exact_rolling" / "task096.onnx"
OUT = Path(__file__).with_name("task096_hash_moment.onnx")

# Legal ambiguous (row span, pixel count, horizontal centered moment) keys.
CASES = {
    2: {3: {2: 10}, 4: {24: 18, 68: 26, 136: 34, 228: 42},
        5: {20: 10}, 6: {108: 18, 264: 26, 492: 34, 792: 42}},
    3: {5: {6: 10}, 6: {77: 27, 165: 35, 293: 43},
        7: {178: 27, 374: 35, 650: 43}, 8: {48: 10},
        10: {640: 27, 1220: 35, 2000: 43}},
    4: {8: {191: 36, 335: 44}, 9: {386: 36, 702: 44},
        10: {664: 36, 1180: 44}, 14: {2184: 36, 3612: 44}},
}


def main():
    model = onnx.load(SRC)
    nodes = list(model.graph.node)
    assert nodes[45].output[0] == "col_sum_full"
    assert nodes[76].output[0] == "ambiguous_code"

    replacement = [
        helper.make_node("Einsum", ["input", "x_coords_f32"],
                         ["x_sum_all"], equation="nchw,w->c"),
        helper.make_node("Einsum", ["input", "x_sq_f32"],
                         ["x_sq_sum_all"], equation="nchw,w->c"),
        helper.make_node("Gather", ["x_sum_all", "top_colors_1"],
                         ["x_sum"], axis=0),
        helper.make_node("Gather", ["x_sq_sum_all", "top_colors_1"],
                         ["x_sq_sum"], axis=0),
        helper.make_node("Mul", ["top_colors_0", "x_sq_sum"],
                         ["x_n_sq_sum"]),
        helper.make_node("Mul", ["x_sum", "x_sum"], ["x_sum_sq"]),
        helper.make_node("Sub", ["x_n_sq_sum", "x_sum_sq"],
                         ["x_variance_f32"]),
        helper.make_node("Cast", ["x_variance_f32"], ["x_variance_i32"],
                         to=onnx.TensorProto.INT32),
        helper.make_node("Cast", ["top_colors_0"], ["selected_count_i32"],
                         to=onnx.TensorProto.INT32),
        helper.make_node("Cast", ["row_span"], ["row_span_i32"],
                         to=onnx.TensorProto.INT32),
        helper.make_node("Mul", ["selected_count_i32", "hash_12_i32"],
                         ["hash_count"]),
        helper.make_node("Mul", ["x_variance_i32", "hash_26_i32"],
                         ["hash_variance"]),
        helper.make_node("Add", ["row_span_i32", "hash_count"],
                         ["hash_partial"]),
        helper.make_node("Add", ["hash_partial", "hash_variance"],
                         ["hash_raw"]),
        helper.make_node("Mod", ["hash_raw", "hash_53_i32"], ["hash_idx"]),
        helper.make_node("Gather", ["ambiguous_hash_lut", "hash_idx"],
                         ["ambiguous_code"], axis=0),
    ]
    model.graph.ClearField("node")
    model.graph.node.extend(nodes[:45] + replacement + nodes[77:])

    lut = np.zeros(53, np.uint8)
    for span, by_count in CASES.items():
        for count, by_variance in by_count.items():
            for variance, code in by_variance.items():
                idx = (span + 12 * count + 26 * variance) % 53
                assert lut[idx] in (0, code), (idx, lut[idx], code)
                lut[idx] = code
    model.graph.initializer.extend([
        numpy_helper.from_array(np.arange(30, dtype=np.float32),
                                "x_coords_f32"),
        numpy_helper.from_array(np.arange(30, dtype=np.float32) ** 2,
                                "x_sq_f32"),
        numpy_helper.from_array(np.asarray(12, np.int32), "hash_12_i32"),
        numpy_helper.from_array(np.asarray(26, np.int32), "hash_26_i32"),
        numpy_helper.from_array(np.asarray(53, np.int32), "hash_53_i32"),
        numpy_helper.from_array(lut, "ambiguous_hash_lut"),
    ])
    used = {name for node in model.graph.node for name in node.input if name}
    kept = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    fixed_shapes = {
        "packed_grid": (onnx.TensorProto.INT32, [11, 11]),
        "color_grid": (onnx.TensorProto.UINT8, [11, 11]),
        "padded_color": (onnx.TensorProto.UINT8, [30, 30]),
    }
    kept_vi = [x for x in model.graph.value_info if x.name not in fixed_shapes]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    model.graph.value_info.extend(
        helper.make_tensor_value_info(name, dtype, shape)
        for name, (dtype, shape) in fixed_shapes.items()
    )
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
