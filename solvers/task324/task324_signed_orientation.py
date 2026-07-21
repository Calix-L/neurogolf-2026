#!/usr/bin/env python3
"""Experimental one-channel signed orientation packing for task324."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v250_exact_rolling" / "task324.onnx"
OUT = Path(__file__).with_name("task324.onnx")


def main() -> None:
    model = onnx.load(SRC)
    inits = {item.name: item for item in model.graph.initializer}
    w1 = numpy_helper.to_array(inits["diag_stage1"]).astype(np.int8)
    w2 = numpy_helper.to_array(inits["diag_stage2"]).astype(np.int8)
    packed1 = (128 + w1[0:1].astype(np.int16) - w1[1:2].astype(np.int16)).astype(np.uint8)
    packed2 = (128 + w2[:, 0:1].astype(np.int16) - w2[:, 1:2].astype(np.int16)).astype(np.uint8)

    for name in ("diag_stage1", "diag_stage2"):
        model.graph.initializer.remove(inits[name])
    model.graph.initializer.extend([
        numpy_helper.from_array(packed1, name="diag_stage1_signed"),
        numpy_helper.from_array(packed2, name="diag_stage2_signed"),
        numpy_helper.from_array(np.asarray(128, np.uint8), name="center_u8"),
    ])

    first, second, threshold = model.graph.node[10:13]
    assert first.op_type == second.op_type == "QLinearConv"
    first.input[3] = "diag_stage1_signed"
    first.input[5] = "center_u8"
    first.input[7] = "center_u8"
    first.output[0] = "diag_signed"
    second.input[0] = "diag_signed"
    second.input[2] = "center_u8"
    second.input[3] = "diag_stage2_signed"
    second.input[5] = "center_u8"
    second.input[7] = "center_u8"
    threshold.input[1] = "center_u8"

    # Remove stale inferred metadata before strict re-inference.
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
