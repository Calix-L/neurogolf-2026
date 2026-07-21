#!/usr/bin/env python3
"""Repair task219's omitted +2 alignment case in the dynamic pattern matcher."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v322_mechanical" / "task219.onnx"
OUTPUT = Path(__file__).with_name("task219_five_shift.onnx")


def main() -> None:
    model = onnx.load(SOURCE)
    source_shapes = {
        value.name: [dim.dim_value for dim in value.type.tensor_type.shape.dim]
        for value in model.graph.value_info
        if value.type.HasField("tensor_type")
        and all(dim.HasField("dim_value") for dim in value.type.tensor_type.shape.dim)
    }
    init = {item.name: item for item in model.graph.initializer}
    init["pattern_pad_i64"].CopyFrom(
        numpy_helper.from_array(np.asarray([0, 2, 0, 2], np.int64), "pattern_pad_i64")
    )
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([4], np.int64), "four_i64")
    )
    model.graph.initializer.append(
        numpy_helper.from_array(np.asarray([0, 1, 2, 3], np.int64), "reduce_all_axes_i64")
    )

    rebuilt = []
    for index, node in enumerate(model.graph.node):
        if node.op_type == "ConvInteger" and node.output[0] in {
            "con_210_convsel_reverse4d", "con_362_convsel_reverse4d",
            "con_514_score4_convsel_reverse4d", "con_286_convsel_reverse4d",
        }:
            for attr in node.attribute:
                if attr.name == "pads":
                    attr.ints[:] = [0, 2, 0, 2]
        if node.output and node.output[0] in {"arg_211", "arg_363", "arg_287"}:
            node.input[0] = "four_i64"
        matcher = {
            "con_210_convsel_reverse4d": "con_210_convsel_target4d",
            "con_362_convsel_reverse4d": "con_362_convsel_target4d",
            "con_514_score4_convsel_reverse4d": "con_514_score4_convsel_target4d",
            "con_286_convsel_reverse4d": "con_286_convsel_target4d",
        }.get(node.output[0] if node.output else "")
        if matcher is not None:
            rebuilt.append(node)
            score = node.output[0]
            rebuilt.extend([
                helper.make_node("Cast", [matcher], [score + "_target_i32"],
                                 to=onnx.TensorProto.INT32),
                helper.make_node("ReduceSum", [score + "_target_i32",
                                                "reduce_all_axes_i64"],
                                 [score + "_target_count_i32"], keepdims=0),
                helper.make_node("Equal", [score, score + "_target_count_i32"],
                                 [score + "_exact_b"]),
                helper.make_node("Cast", [score + "_exact_b"],
                                 [score + "_exact_u8"], to=onnx.TensorProto.UINT8),
            ])
            continue
        if node.op_type == "ArgMax" and node.input[0] in {
            "con_210_convsel_reverse4d", "con_362_convsel_reverse4d",
            "con_514_score4_convsel_reverse4d", "con_286_convsel_reverse4d",
        }:
            node.input[0] += "_exact_u8"
        if node.output and node.output[0] == "arg_515_direct_4d":
            rebuilt.extend([
                helper.make_node(
                    "ArgMax", ["con_514_score4_convsel_reverse4d_exact_u8"],
                    ["arg_515_direct_3d"], axis=3, keepdims=0, select_last_index=1,
                ),
                helper.make_node(
                    "Reshape", ["arg_515_direct_3d", "k_11"],
                    ["arg_515_direct_rev"],
                ),
                helper.make_node(
                    "Sub", ["four_i64", "arg_515_direct_rev"], ["arg_515"]
                ),
            ])
            continue
        if node.output and node.output[0] in {"arg_515_direct_2", "arg_515"}:
            continue
        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    for value in model.graph.value_info:
        shape = value.type.tensor_type.shape
        if all(dim.HasField("dim_value") and dim.dim_value > 0 for dim in shape.dim):
            continue
        dims = source_shapes.get(value.name)
        if dims is None:
            if value.name == "arg_515_direct_3d":
                dims = [1, 1, 1]
            elif value.name == "arg_515_direct_rev":
                dims = [1]
        if dims is not None:
            del shape.dim[:]
            for dim in dims:
                shape.dim.add().dim_value = dim
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
