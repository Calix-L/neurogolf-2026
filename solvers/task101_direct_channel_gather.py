#!/usr/bin/env python3
"""Avoid materializing task101's blue 17x20 channel crop."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v140_best_merge" / "task101.onnx"
OUTPUT = Path(__file__).resolve().parent / "task101_direct_channel_gather.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt = []
    # The source sprite is the only object containing blue.  Row/column sums
    # therefore have exactly the same nonzero support as the old ReduceMaxes.
    skip_outputs = {
        "0", "aP", "aQ", "aR", "aS",
    }
    for node in model.graph.node:
        out = node.output[0]
        if out in skip_outputs:
            continue
        if out == "4":
            rebuilt.append(helper.make_node(
                "Einsum", ["input", "blue_selector", "coord_priority"], ["4"],
                equation="bchw,c,h->bh"
            ))
        elif out == "row_arg2":
            rebuilt.append(helper.make_node("ArgMax", ["4"], ["row_arg2"], axis=1, keepdims=0))
        elif out == "8":
            rebuilt.append(helper.make_node(
                "Einsum", ["input", "blue_selector", "coord_priority"], ["8"],
                equation="bchw,c,w->bw"
            ))
        elif out == "col_arg2":
            rebuilt.append(helper.make_node("ArgMax", ["8"], ["col_arg2"], axis=1, keepdims=0))
        elif out == "aT":
            rebuilt.extend([
                helper.make_node("Cast", ["aF"], ["src_r0_64"], to=TensorProto.INT64),
                helper.make_node("Cast", ["aG"], ["src_c0_64"], to=TensorProto.INT64),
                helper.make_node("Add", ["aF", "v"], ["src_r1"]),
                helper.make_node("Add", ["aG", "v"], ["src_c1"]),
                helper.make_node("Cast", ["src_r1"], ["src_r1_64"], to=TensorProto.INT64),
                helper.make_node("Cast", ["src_c1"], ["src_c1_64"], to=TensorProto.INT64),
                helper.make_node("Concat", ["src_channel_start", "src_r0_64", "src_c0_64"],
                                 ["src_starts"], axis=0),
                helper.make_node("Concat", ["src_channel_end", "src_r1_64", "src_c1_64"],
                                 ["src_ends"], axis=0),
                helper.make_node("Slice", ["input", "src_starts", "src_ends", "k"], ["src_blue_f"]),
                helper.make_node("Cast", ["src_blue_f"], ["src_blue_b"], to=TensorProto.BOOL),
                helper.make_node("Reshape", ["src_blue_b", "r"], ["aT"]),
            ])
        else:
            rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    model.graph.initializer.extend([
        numpy_helper.from_array(np.eye(10, dtype=np.float32)[1], "blue_selector"),
        numpy_helper.from_array(np.power(10.0, np.arange(29, -1, -1)).astype(np.float32),
                                "coord_priority"),
        numpy_helper.from_array(np.array([1], np.int64), "src_channel_start"),
        numpy_helper.from_array(np.array([2], np.int64), "src_channel_end"),
    ])

    used_inputs = {name for node in model.graph.node for name in node.input if name}
    kept_initializers = [init for init in model.graph.initializer if init.name in used_inputs]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)

    stale = skip_outputs | {"4", "8", "row_arg2", "col_arg2", "aT"}
    kept = [value for value in model.graph.value_info if value.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    # Shape inference cannot prove the fixed four-element dynamic Slice extent.
    for value in model.graph.value_info:
        if value.name in {"src_blue_f", "src_blue_b"}:
            del value.type.tensor_type.shape.dim[:]
            for size in (1, 1, 4, 4):
                value.type.tensor_type.shape.dim.add().dim_value = size
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
