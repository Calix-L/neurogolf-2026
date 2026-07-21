#!/usr/bin/env python3
"""Shorten task187's packed vertical core, then restore its 25-row mask.

The generator keeps actual box interiors away from the final rows.  This
builder is intentionally an experimental ablation: correctness is established
by the normal fixed/fresh gates rather than assumed from the construction.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent


def build(rows: int) -> Path:
    model = onnx.load(ROOT / "tmp_v98" / "task187.onnx")
    arrays = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}

    # The packed core starts at safe_name_36.  Keep the original row-zero
    # boundary mask; truncated rows use the ordinary interior mask.
    arrays["safe_name_29"] = np.array([rows], dtype=np.int64)
    arrays["safe_name_6"] = arrays["safe_name_6"][:, :, :rows, :].copy()
    arrays["safe_name_6"][:, :, -1, :] = np.uint32(0xFFFFFFFF)

    # Recreate the clamped vertical shifts at the shorter extent.
    down = {7: 1, 8: 2, 9: 4, 10: 8}
    up = {11: 1, 12: 2, 13: 4, 14: 5, 15: 8, 16: 9}
    base = np.arange(rows)
    for name, amount in down.items():
        arrays[f"safe_name_{name}"] = np.minimum(base + amount, rows - 1).astype(np.int64)
    for name, amount in up.items():
        arrays[f"safe_name_{name}"] = np.maximum(base - amount, 0).astype(np.int64)

    # Re-emit initializers so their tensor dimensions agree with the arrays.
    rewritten = []
    for item in model.graph.initializer:
        rewritten.append(numpy_helper.from_array(arrays[item.name], item.name))
    rewritten.extend([
        numpy_helper.from_array(np.array([0, 25 - rows], np.int64), "core_pads"),
        numpy_helper.from_array(np.array([2], np.int64), "core_axes"),
    ])
    del model.graph.initializer[:]
    model.graph.initializer.extend(rewritten)

    nodes = []
    for index, node in enumerate(model.graph.node):
        if index == 71:
            # Keep the XOR result private and restore the public 25-row name
            # with a zero pad before unpacking.
            node.output[0] = "cropped_safe_name_101"
            nodes.append(node)
            nodes.append(helper.make_node(
                "Pad",
                ["cropped_safe_name_101", "core_pads", "", "core_axes"],
                ["safe_name_101"],
            ))
        else:
            nodes.append(node)
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.value_info[:]

    target = OUT / f"task187_crop_core_{rows}.onnx"
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, target)
    return target


for row_count in (24, 23, 22, 21, 20):
    print(build(row_count))
