#!/usr/bin/env python3
"""Swap task328's in-grid background and out-of-grid label codes."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v303_safe165_216_exact" / "task328.onnx"
OUTPUT = Path(__file__).resolve().parent / "task328_bgcode.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    rebuilt = []
    for node in nodes:
        out = node.output[0] if node.output else ""
        if out in {"rIn", "cIn", "r_oob", "c_oob", "label"}:
            continue
        clone = onnx.NodeProto()
        clone.CopyFrom(node)
        if out == "colorF2":
            # Tied cells are in-grid background, encoded as 10.
            clone.input[1] = "ten_u8"
        elif out == "evenU8":
            # The final selector needs BOOL: even iff the old odd bit is zero.
            clone.CopyFrom(helper.make_node(
                "Equal", ["parOdd", "zero_u8"], ["evenB"], name="evenB"
            ))
        elif out == "coreLabel":
            # Odd cells are also in-grid background.  Emit the final label
            # directly, removing the separate OOB override tensor.
            clone.CopyFrom(helper.make_node(
                "Where", ["evenB", "colorF2", "ten_u8"], ["label"], name="label"
            ))
        elif out == "labelPad":
            clone.input[2] = "zero_u8"
        rebuilt.append(clone)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    color = next(x for x in model.graph.initializer if x.name == "colorIdx")
    values = numpy_helper.to_array(color).copy()
    values[0, 0, 0, 0] = 10
    color.CopyFrom(numpy_helper.from_array(values.astype(np.uint8), "colorIdx"))
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
