#!/usr/bin/env python3
"""Compact task191 reference extraction and bounded motif-count arithmetic."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
OUT = HERE / "task191_compact_extract_sum_i8.onnx"

m = onnx.load(ROOT / "tmp_v98" / "task191.onnx")
g = m.graph
del g.value_info[:]

def node_by_output(name):
    return next(n for n in g.node if name in n.output)

def remove_outputs(names):
    names = set(names)
    for n in list(g.node):
        if names.intersection(n.output):
            g.node.remove(n)

# A blue rectangle's full top/bottom (left/right) edges have the unique maximum
# directional blue count.  ArgMax's last-index mode therefore replaces the
# bool threshold, reverse Slice, second ArgMax, and coordinate subtraction.
for summary, first_old, last_old, first_new, last_new in (
    ("row_has", "row_r0n", "row_am_rev", "row_r0n", "row_r1n"),
    ("col_has", "col_r0n", "col_am_rev", "col_r0n", "col_r1n"),
):
    first = node_by_output(first_old)
    last = node_by_output(last_old)
    first.input[0] = summary
    first.output[0] = first_new
    last.input[0] = summary
    last.output[0] = last_new
    last.attribute.extend([helper.make_attribute("select_last_index", 1)])
remove_outputs({"row_pos_b", "row_pos", "row_rev", "col_pos_b", "col_pos",
                "col_rev", "row_r1n", "col_r1n"})
# The removal above also selects the old Sub producers sharing the final names,
# so reinsert/rename the retained last-index ArgMax nodes if necessary.
for summary, oldrev, out in (("row_has", "row_am_rev", "row_r1n"),
                             ("col_has", "col_am_rev", "col_r1n")):
    # Locate the ArgMax by its still-live former reverse output or rebuild it.
    if not any(out in n.output for n in g.node):
        g.node.insert(4, helper.make_node("ArgMax", [summary], [out], axis=0,
                                         keepdims=0, select_last_index=1,
                                         name=out + "_last"))

# Reference origin scalars feed coordinate vectors directly.  Clipping remains
# necessary for Gather, while the existing rect mask suppresses clipped values
# beyond the guaranteed in-grid blue reference rectangle.
row_add = node_by_output("small_pad_25_row_coords")
col_add = node_by_output("small_pad_25_col_coords")
row_add.input[0] = "row_r0n"
col_add.input[0] = "col_r0n"
remove_outputs({"r0u", "c0u", "slc_starts", "small_pad_25_row_start",
                "small_pad_25_col_start", "small_pad_25_row_valid",
                "small_pad_25_col_valid", "small_pad_25_row_valid_2d",
                "small_pad_25_valid", "patch"})
for n in g.node:
    for i, x in enumerate(n.input):
        if x == "patch":
            n.input[i] = "small_pad_25_gathered"

# The motif contains at most nine ones.  Sum and affine bias arithmetic are
# exact in FP16; cast only the final scalar required by QLinearConv bias.
cast_i32 = node_by_output("motif_i32_sum")
cast_i8 = node_by_output("motif_i8")
cast_i32.output[0] = "motif_i8"
cast_i32.output[0] = "motif_f16_sum"
cast_i32.attribute[0].i = TensorProto.FLOAT16
reduce = node_by_output("total_motif_i32")
reduce.input[0] = "motif_f16_sum"
reduce.output[0] = "total_motif_f16"
mul = node_by_output("two_total_i32")
mul.input[:] = ["total_motif_f16", "two_f16_bias"]
mul.output[0] = "two_total_f16"
sub = node_by_output("bias_val_i32")
sub.input[:] = ["one_f16_bias", "two_total_f16"]
sub.output[0] = "bias_val_f16"
expand = node_by_output("conv_bias_i32_q")
expand.input[0] = "bias_val_i32"
idx = list(g.node).index(expand)
g.node.insert(idx, helper.make_node("Cast", ["bias_val_f16"], ["bias_val_i32"],
                                    name="cast_bias_i32", to=TensorProto.INT32))
g.initializer.extend([
    numpy_helper.from_array(np.array(1, np.float16), "one_f16_bias"),
    numpy_helper.from_array(np.array(2, np.float16), "two_f16_bias"),
])

# Remove constants no longer referenced after both rewrites.
used = {x for n in g.node for x in n.input}
for init in list(g.initializer):
    if init.name not in used:
        g.initializer.remove(init)

onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
