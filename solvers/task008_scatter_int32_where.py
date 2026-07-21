#!/usr/bin/env python3
"""Prototype task008 fused-output ScatterND with INT32 indices and Where updates."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task008_radical" / "scatter_rectangle" / "task008.onnx"
OUTPUT = Path(__file__).with_name("task008_scatter_int32_where.onnx")


def build():
    model = onnx.load(SOURCE)
    nodes = []
    removed = {
        "zero_flat", "one_flat", "not_red_flat", "one_row", "zero_row",
        "not_red_row", "red_row", "scatter_updates",
    }
    for node in model.graph.node:
        out = node.output[0] if node.output else ""
        if out in removed:
            continue
        if out in {"crop_h", "crop_w"}:
            nodes.append(helper.make_node(
                "Cast", [node.input[0]], [out], to=TensorProto.INT32,
            ))
            continue
        if out == "offsets_flat":
            node.attribute[0].i = TensorProto.INT32
        if out == "output":
            nodes.extend([
                helper.make_node("Greater", ["red_flat", "float_zero"], ["red_pos"]),
                helper.make_node("Unsqueeze", ["red_pos", "axis0"], ["red_pos_row"]),
                helper.make_node(
                    "Where", ["red_pos_row", "updates_red", "updates_black"],
                    ["scatter_updates"],
                ),
            ])
        nodes.append(node)

    arrays = {item.name: numpy_helper.to_array(item) for item in model.graph.initializer}
    replacements = {
        "range_zero": np.asarray(0, dtype=np.int32),
        "range_one": np.asarray(1, dtype=np.int32),
        "float_zero": np.asarray(0, dtype=np.float32),
        # Rows are old-bg, old-red, new-bg, new-red.
        "updates_red": np.asarray([[1], [0], [0], [1]], dtype=np.float32),
        "updates_black": np.asarray([[1], [0], [1], [0]], dtype=np.float32),
    }
    used = {name for node in nodes for name in node.input if name}
    kept = [
        item for item in model.graph.initializer
        if item.name in used and item.name not in replacements
    ]
    kept.extend(
        numpy_helper.from_array(value, name)
        for name, value in replacements.items() if name in used
    )
    del model.graph.node[:]
    model.graph.node.extend(nodes)
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)

    # Concrete planner hints for the first fixed example (2x4 crop, N=8).
    placeholders = {
        "redcrop": (1, 1, 2, 4),
        "linear": (8,), "local_r": (8,), "local_c": (8,), "local_zero": (8,),
        "local_zero_col": (8, 1), "local_r_col": (8, 1), "local_c_col": (8, 1),
        "local_indices": (8, 4), "local_indices_u": (1, 8, 4),
        "indices_4n4": (4, 8, 4), "red_flat": (8,), "red_pos": (8,),
        "red_pos_row": (1, 8), "scatter_updates": (4, 8),
    }
    for vi in model.graph.value_info:
        shape = placeholders.get(vi.name)
        if shape is None:
            continue
        dims = vi.type.tensor_type.shape.dim
        del dims[:]
        for size in shape:
            dims.add().dim_value = size
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
