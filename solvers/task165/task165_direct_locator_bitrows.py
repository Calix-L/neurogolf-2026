#!/usr/bin/env python3
"""Direct kite locator and packed per-column last-row decoder for task165."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task165.onnx"
OUTPUT = HERE / "task165_direct_locator_bitrows.onnx"

model = onnx.load(SOURCE)
nodes = list(model.graph.node)

# A float Conv can read channel zero of the original one-hot input directly.
# Its valid output positions are exactly the old 20x16 crop followed by the
# 4x7 template QLinearConv.
locator = [
    helper.make_node(
        "Conv", ["input", "direct_template_f32"], ["background_count"],
        kernel_shape=[4, 7], pads=[0, -2, -10, -12],
    ),
    helper.make_node("ReduceMin", ["background_count"], ["rowscore"],
                     axes=[3], keepdims=0),
    helper.make_node("ArgMin", ["rowscore"], ["r0"], axis=2, keepdims=0),
    helper.make_node("ReduceMin", ["background_count"], ["colscore"],
                     axes=[2], keepdims=0),
    helper.make_node("ArgMin", ["colscore"], ["c0"], axis=2, keepdims=0),
]
nodes[:7] = locator

# Sum powers of two for every non-background pixel in a column.  The highest
# set bit is its final foreground row.  Clamp empty columns to one before log;
# the downstream active-column test discards their decoded zero.
start = next(i for i, node in enumerate(nodes)
             if node.output == ["column_min_background"])
end = next(i for i, node in enumerate(nodes) if node.output == ["maxrow30"])
last_rows = [
    helper.make_node(
        "Einsum", ["input", "nonbg_selector_f32", "row_bits_f32"],
        ["column_bits_f32"], equation="nchw,qc,ih->nqiw",
    ),
    helper.make_node("Max", ["column_bits_f32", "one_f32"],
                     ["column_bits_safe_f32"]),
    helper.make_node("Log", ["column_bits_safe_f32"], ["column_log_f32"]),
    helper.make_node("Mul", ["column_log_f32", "inv_ln2_f32"],
                     ["column_log2_f32"]),
    helper.make_node("Add", ["column_log2_f32", "log_epsilon_f32"],
                     ["column_last_row_f32"]),
    helper.make_node("Cast", ["column_last_row_f32"], ["maxrow30"],
                     to=TensorProto.UINT8),
]
nodes[start:end + 1] = last_rows
del model.graph.node[:]
model.graph.node.extend(nodes)

template = np.zeros((1, 10, 4, 7), dtype=np.float32)
template[0, 0] = np.asarray([
    [0, 0, 0, 1, 0, 0, 0],
    [0, 0, 1, 1, 1, 0, 0],
    [0, 1, 1, 0, 1, 1, 0],
    [1, 0, 0, 0, 0, 0, 1],
], dtype=np.float32)
nonbg = np.ones((1, 10), dtype=np.float32)
nonbg[0, 0] = 0
model.graph.initializer.extend([
    numpy_helper.from_array(template, "direct_template_f32"),
    numpy_helper.from_array(nonbg, "nonbg_selector_f32"),
    numpy_helper.from_array(
        np.power(2.0, np.arange(30, dtype=np.float32)).reshape(1, 30),
        "row_bits_f32",
    ),
    numpy_helper.from_array(np.asarray(1.0, dtype=np.float32), "one_f32"),
    numpy_helper.from_array(np.asarray(1.0 / np.log(2.0), dtype=np.float32),
                            "inv_ln2_f32"),
    numpy_helper.from_array(np.asarray(1e-4, dtype=np.float32), "log_epsilon_f32"),
])

used = {name for node in nodes for name in node.input if name}
kept = [value for value in model.graph.initializer if value.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
