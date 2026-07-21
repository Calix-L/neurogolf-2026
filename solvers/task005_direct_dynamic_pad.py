#!/usr/bin/env python3
"""Fuse task005's dynamic 21x21 Slice and fixed 30x30 Pad.

The canonical ray canvas is 27x27.  The old graph crops rows/columns starting
at ``6-r0`` and then pads nine cells at the bottom/right.  Negative Pad values
can express the crop directly; the matching positive end pads keep the final
shape fixed at 30x30.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v282_exact_rolling" / "task005.onnx"
OUTPUT = HERE / "task005_direct_dynamic_pad.onnx"


model = onnx.load(SOURCE)
nodes = list(model.graph.node)
first = next(i for i, n in enumerate(nodes) if n.output == ["all_rays_starts"])
last = next(i for i, n in enumerate(nodes) if n.output == ["label30_162"])

replacement = [
    helper.make_node("Sub", ["r0_raw_23", "six_i64"], ["pad_top_i64"]),
    helper.make_node("Sub", ["c0_raw_25", "six_i64"], ["pad_left_i64"]),
    helper.make_node("Sub", ["nine_i64", "r0_raw_23"], ["pad_bottom_i64"]),
    helper.make_node("Sub", ["nine_i64", "c0_raw_25"], ["pad_right_i64"]),
    helper.make_node(
        "Concat",
        [
            "zero2_i64", "pad_top_i64", "pad_left_i64",
            "zero2_i64", "pad_bottom_i64", "pad_right_i64",
        ],
        ["dynamic_pad30_i64"],
        axis=0,
    ),
    helper.make_node(
        "Pad", ["all_rays_group", "dynamic_pad30_i64", "pad_val"],
        ["label30_162"], mode="constant",
    ),
]
nodes[first:last + 1] = replacement
del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray([6], dtype=np.int64), "six_i64"),
    numpy_helper.from_array(np.asarray([9], dtype=np.int64), "nine_i64"),
    numpy_helper.from_array(np.asarray([0, 0], dtype=np.int64), "zero2_i64"),
])

used = {name for node in model.graph.node for name in node.input if name}
kept = [value for value in model.graph.initializer if value.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
# These three source annotations belong to the deleted Slice path.  The local
# scorer counts every retained value_info tensor, even when it has no producer.
obsolete = {"all_rays_starts", "all_rays_ends", "all_rays_padded"}
kept_vi = [value for value in model.graph.value_info if value.name not in obsolete]
del model.graph.value_info[:]
model.graph.value_info.extend(kept_vi)
# Preserve the source model's audited static value_info.  ONNX shape inference
# cannot prove that the dynamic negative/positive pads sum to three, but the
# arithmetic above guarantees the original fixed 30x30 result.
onnx.checker.check_model(model, full_check=True)
HERE.mkdir(exist_ok=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
