#!/usr/bin/env python3
"""Keep task280's bounded selector and coordinate chains in INT32."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v188_pool" / "task280.onnx"
OUTPUT = Path(__file__).resolve().parent / "task280_i32_indices.onnx"


I32_INITIALIZERS = {
    "zeros_1x2_i64",
    "zero2_col_i64",
    "three2_col_i64",
    "batch4",
    "chan2_4",
    "off_p0_p1",
    "off_p0_m1",
    "off_p1_p0",
    "off_m1_p0",
}

DIRECTION_CASTS = {"dir_left64", "dir_right64", "dir_up64", "dir_down64"}


def main() -> None:
    model = onnx.load(SOURCE)
    rebuilt: list[onnx.NodeProto] = []
    for node in model.graph.node:
        # Only the two TopK indices need an explicit boundary Cast.  Every
        # downstream arithmetic and GatherND index remains INT32.
        node.input[:] = [
            "ridx_i32" if name == "ridx" else
            "cidx_i32" if name == "cidx" else name
            for name in node.input
        ]
        if node.output and node.output[0] in DIRECTION_CASTS:
            next(attr for attr in node.attribute if attr.name == "to").i = TensorProto.INT32
        rebuilt.append(node)
        if "ridx" in node.output:
            rebuilt.append(helper.make_node("Cast", ["ridx"], ["ridx_i32"], to=TensorProto.INT32))
        if "cidx" in node.output:
            rebuilt.append(helper.make_node("Cast", ["cidx"], ["cidx_i32"], to=TensorProto.INT32))
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    converted = []
    for item in model.graph.initializer:
        if item.name in I32_INITIALIZERS:
            values = numpy_helper.to_array(item)
            assert np.array_equal(values, values.astype(np.int32))
            converted.append(
                numpy_helper.from_array(values.astype(np.int32), item.name)
            )
        else:
            converted.append(item)
    del model.graph.initializer[:]
    model.graph.initializer.extend(converted)

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
