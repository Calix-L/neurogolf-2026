"""Compact task396: sliced box-color search, direct vertical ArgMax, u8 bit count."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v174_followup" / "task396.onnx"


def build(out: Path, use_u8_sum: bool) -> None:
    m = onnx.load(SRC)
    original_vi = list(m.graph.value_info)
    nodes = []
    for node in m.graph.node:
        out0 = node.output[0] if node.output else ""
        # Replace masked full-color ArgMax with colors 1:10, then restore offset.
        if out0 == "cnt_box":
            nodes.append(helper.make_node(
                "Slice", ["cnt", "one_i", "ten_i", "one_i"], ["cnt_nonbg"],
                name="compact_nonbg_counts"))
            continue
        if out0 == "boxcolor":
            arg = helper.make_node("ArgMax", ["cnt_nonbg"], ["boxcolor0"],
                                   name="compact_nonbg_argmax", axis=1, keepdims=0)
            add = helper.make_node("Add", ["boxcolor0", "one_i"], ["boxcolor"],
                                   name="compact_restore_color_offset")
            nodes.extend([arg, add])
            continue
        if out0 == "boxp1":
            continue
        if out0 == "m0_ends":
            nodes.append(helper.make_node("Add", ["m0_starts", "extent18"],
                                          ["m0_ends"], name="compact_m0_ends"))
            continue
        # Vbits' final dimension is one, so this ReduceMax is an identity.
        if out0 == "VrowMax":
            continue
        if out0 == "brow":
            node.input[0] = "Vbits"
            nodes.append(node)
            continue
        if out0 in {"brow8", "bcol8"}:
            continue
        if out0 == "ends_c":
            nodes.append(helper.make_node("Add", ["starts_c", "extent8"],
                                          ["ends_c"], name="compact_crop_ends"))
            continue
        if out0 == "Svf":
            node.attribute[0].i = TensorProto.UINT8
            nodes.append(node)
            continue
        if out0 == "tall_f":
            nodes.append(helper.make_node(
                "ArgMax", ["Svf"], ["tall_f"], name="compact_tall_last_bit",
                axis=3, keepdims=1, select_last_index=1))
            continue
        if out0 == "rowok":
            nodes.append(helper.make_node("LessOrEqual", ["rowiota8", "tall_f"],
                                          ["rowok"], name="compact_row_extent"))
            continue
        nodes.append(node)

    m.graph.ClearField("node")
    m.graph.node.extend(nodes)
    kept = [x for x in m.graph.initializer
            if x.name not in {"nzmask", "zerof", "c1818", "eight_i", "ax3",
                              "rowiota8"}]
    kept.append(numpy_helper.from_array(np.array([10], dtype=np.int64), "ten_i"))
    kept.append(numpy_helper.from_array(np.array([1, 18, 18], dtype=np.int64),
                                        "extent18"))
    kept.append(numpy_helper.from_array(np.array([1, 8, 8], dtype=np.int64),
                                        "extent8"))
    kept.append(numpy_helper.from_array(np.arange(8, dtype=np.int64).reshape(1, 1, 8, 1),
                                        "rowiota8"))
    m.graph.ClearField("initializer")
    m.graph.initializer.extend(kept)
    m.graph.ClearField("value_info")
    m.graph.value_info.extend(
        x for x in original_vi if x.name not in {
            "cnt_box", "VrowMax", "brow", "boxp1", "brow8", "bcol8",
            "Svf", "tall_f", "rowok"
        }
    )
    m.graph.value_info.extend([
        helper.make_tensor_value_info("cnt_nonbg", TensorProto.FLOAT, [1, 9]),
        helper.make_tensor_value_info("boxcolor0", TensorProto.INT64, [1]),
        helper.make_tensor_value_info("brow", TensorProto.INT64, [1, 1, 1]),
        helper.make_tensor_value_info("Svf", TensorProto.UINT8, [1, 1, 1, 8]),
        helper.make_tensor_value_info("tall_f", TensorProto.INT64, [1, 1, 1, 1]),
        helper.make_tensor_value_info("rowok", TensorProto.BOOL, [1, 1, 8, 1]),
    ])
    m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
    onnx.checker.check_model(m, full_check=True)
    onnx.save(m, out)
    print(out)


build(HERE / "task396_compact_safe.onnx", False)
