#!/usr/bin/env python3
"""Use INT8 for bounded task280 coordinate arithmetic, cast only at GatherND."""

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task280.onnx"
OUTPUT = Path(__file__).resolve().parent / "task280_i8_indices.onnx"

I8_INITIALIZERS = {
    "zeros_1x2_i64", "zero2_col_i64", "three2_col_i64", "batch4", "chan2_4",
    "off_p0_p1", "off_p0_m1", "off_p1_p0", "off_m1_p0",
}
GATHERND_INDICES = {
    "verify_idx", "g_right1_idx", "g_left1_idx", "g_down1_idx", "g_up1_idx",
    "in2_idx", "in3_idx", "in4_idx", "in5_idx",
}
I8_CAST_OUTPUTS = {"dir_left64", "dir_right64", "dir_up64", "dir_down64"}
DROP_CASTS = {
    "rows_col": "idx_rows", "cols_col": "idx_cols",
    "step_c_f16": "step_c_col", "step_r_f16": "step_r_col",
}


def main():
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    # TopK indices are fixed INT64. Narrow once; every value is in [0, 29].
    replacements = {"ridx": "ridx_i8", "cidx": "cidx_i8", **DROP_CASTS}
    rebuilt = []
    for node in nodes:
        out = node.output[0] if node.output else ""
        if out in DROP_CASTS:
            continue
        node.input[:] = [replacements.get(name, name) for name in node.input]
        if out in I8_CAST_OUTPUTS:
            next(attr for attr in node.attribute if attr.name == "to").i = TensorProto.INT8
        rebuilt.append(node)
        if "ridx" in node.output:
            rebuilt.append(helper.make_node("Cast", ["ridx"], ["ridx_i8"], to=TensorProto.INT8))
        if "cidx" in node.output:
            rebuilt.append(helper.make_node("Cast", ["cidx"], ["cidx_i8"], to=TensorProto.INT8))
        if out in GATHERND_INDICES:
            rebuilt.append(helper.make_node("Cast", [out], [out + "_i64"], to=TensorProto.INT64))

    # GatherND is specified to require INT64 indices; redirect only that edge.
    for node in rebuilt:
        if node.op_type == "GatherND":
            node.input[1] = node.input[1] + "_i64"
    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    converted = []
    for item in model.graph.initializer:
        if item.name in I8_INITIALIZERS:
            values = numpy_helper.to_array(item)
            assert np.array_equal(values, values.astype(np.int8))
            converted.append(numpy_helper.from_array(values.astype(np.int8), item.name))
        else:
            converted.append(item)
    del model.graph.initializer[:]
    model.graph.initializer.extend(converted)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
