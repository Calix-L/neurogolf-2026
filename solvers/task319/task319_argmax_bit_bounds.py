#!/usr/bin/env python3
"""Replace six bitmap bound sums with direct shifted-bit ArgMax scans."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
BASE = ROOT / "tmp_v174_followup" / "task319.onnx"

model = onnx.load(BASE)
replace = {
    "bm_c1": ("bm_c1_or18", "safe_name_55", "safe_name_56"),
    "bm_c2": ("bm_c2_or18", "safe_name_63", "safe_name_64"),
    "bm_c3": ("bm_c3_or18", "safe_name_71", "safe_name_72"),
}
remove_outputs = set()
for prefix in replace:
    remove_outputs.update({
        f"{prefix}_low_bits", f"{prefix}_low_zero",
        f"{prefix}_low_zero_f16", f"{prefix}_first_f16",
        f"{prefix}_high_set", f"{prefix}_high_set_f16",
        f"{prefix}_last_f16",
    })

rebuilt = []
for node in model.graph.node:
    if any(output in remove_outputs for output in node.output):
        continue
    replaced = False
    for prefix, (union, first, last) in replace.items():
        if node.output[0] == first:
            shifted = f"{prefix}_shifted_bits"
            bits32 = f"{prefix}_bits32"
            bits8 = f"{prefix}_bits8"
            rebuilt.extend([
                helper.make_node("BitShift", [union, "bm_bit_shifts"], [shifted],
                                 direction="RIGHT"),
                helper.make_node("BitwiseAnd", [shifted, "safe_name_12"], [bits32]),
                helper.make_node("Cast", [bits32], [bits8], to=onnx.TensorProto.UINT8),
                helper.make_node("ArgMax", [bits8], [first], axis=0, keepdims=0),
            ])
            replaced = True
            break
        if node.output[0] == last:
            prefix_bits = f"{prefix}_bits8"
            rebuilt.append(helper.make_node(
                "ArgMax", [prefix_bits], [last], axis=0, keepdims=0,
                select_last_index=1,
            ))
            replaced = True
            break
    if not replaced:
        rebuilt.append(node)

del model.graph.node[:]
model.graph.node.extend(rebuilt)
kept = [x for x in model.graph.initializer
        if x.name not in {"bm_low_masks", "bm_last_thresholds", "bm_zero_u32"}]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
model.graph.initializer.append(numpy_helper.from_array(
    np.arange(19, dtype=np.uint32), "bm_bit_shifts"
))
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
target = HERE / "task319_argmax_bit_bounds.onnx"
onnx.checker.check_model(model, full_check=True)
onnx.save(model, target)
print(target)
