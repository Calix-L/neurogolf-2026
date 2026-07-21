#!/usr/bin/env python3
"""Store task018's bounded coordinate arithmetic as int8.

All relative/absolute row and column values are in [-8, 23].  Only the
row*24 flattened lookup needs int16 before its final mandatory int64 cast.
"""
from pathlib import Path
import sys

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "solvers"))
from opt_common import topological_sort  # pylint: disable=wrong-import-position

SOURCE = Path(__file__).resolve().parent / "task018_safe_component.onnx"
OUT = Path(__file__).resolve().parent / "task018_safe_coord_i8.onnx"

m = onnx.load(SOURCE)
original_shapes = {}
for value in list(m.graph.input) + list(m.graph.value_info) + list(m.graph.output):
    tensor = value.type.tensor_type
    if tensor.HasField("shape") and all(dim.HasField("dim_value") for dim in tensor.shape.dim):
        original_shapes[value.name] = [dim.dim_value for dim in tensor.shape.dim]

# Boundary values used by the vector transform section but also by the earlier
# float16 compact-sprite construction.  Cast only at the boundary.
boundary = {
    "safe_name_229": "ana_h1m1_i8",
    "safe_name_126": "ana_w1m1_i8",
    "safe_name_531": "ana_h2m1_i8",
    "safe_name_441": "ana_w2m1_i8",
    "compact1_wsize": "ana_w1_i8",
    "compact2_wsize": "ana_w2_i8",
    "compact1_c1r": "ana_c1r1_i8",
    "compact1_c1c": "ana_c1c1_i8",
    "compact2_c1r": "ana_c1r2_i8",
    "compact2_c1c": "ana_c1c2_i8",
}
rounded = {source: f"ana_round_{index}" for index, source in enumerate(boundary)}
extra = [helper.make_node("Round", [source], [rounded[source]]) for source in boundary]
extra.extend(helper.make_node("Cast", [rounded[source]], [target], to=TensorProto.INT8)
             for source, target in boundary.items())

# ORT 1.24 has no int8 Where kernel.  The per-pixel relative coordinates are
# non-negative, so keep that small subchain in uint8 and cast its two selected
# outputs back to int8 before adding the possibly-negative clone origin.
pixel_boundary = {
    "safe_name_229": "ana_h1m1_u8",
    "safe_name_126": "ana_w1m1_u8",
    "safe_name_531": "ana_h2m1_u8",
    "safe_name_441": "ana_w2m1_u8",
    "compact1_wsize": "ana_w1_u8",
    "compact2_wsize": "ana_w2_u8",
}
extra.extend(helper.make_node("Cast", [rounded[source]], [target], to=TensorProto.UINT8)
             for source, target in pixel_boundary.items())
for branch in (1, 2):
    for axis in ("r", "c"):
        extra.append(helper.make_node(
            "Cast", [f"vec{branch}_chosen_{axis}"],
            [f"ana_vec{branch}_chosen_{axis}_i8"], to=TensorProto.INT8))

floors = {}
for node in m.graph.node:
    if (node.op_type == "Floor" and node.output and node.output[0].startswith("vec")
            and node.output[0] != "vec1_qrow"):
        floors[node.output[0]] = node.input[0]

nodes = []
flat_casts = set()
for node in m.graph.node:
    if node.output and node.output[0] in floors:
        continue
    node.input[:] = [floors.get(value, value) for value in node.input]
    output = node.output[0] if node.output else ""

    # Existing casts that introduce the vector coordinates.
    if output == "safe_name_81":
        for attr in node.attribute:
            if attr.name == "to":
                attr.i = TensorProto.INT16
    if output in {
        "compact1_c2_index", "compact1_c3_index",
        "compact2_c2_index", "compact2_c3_index",
    }:
        for attr in node.attribute:
            if attr.name == "to":
                attr.i = TensorProto.INT8
    if output in {"compact1_indices16", "compact2_indices16"}:
        for attr in node.attribute:
            if attr.name == "to":
                attr.i = TensorProto.UINT8

    in_vector = output.startswith("vec") or any(value.startswith("vec") for value in node.input)
    if in_vector:
        node.input[:] = [boundary.get(value, value) for value in node.input]
        node.input[:] = [
            "ana_zero_i8" if value == "safe_name_18" else
            "ana_23_i8" if value == "safe_name_17" else
            "ana_24_i8" if value == "safe_name_25" else value
            for value in node.input
        ]

    # Clone locations are flattened 24x24 indices (up to 575); divide/mod in
    # int16, then narrow the resulting row/column coordinates to int8.
    if output in {"vec1_qdiv", "vec1_qcol"}:
        node.input[:] = ["safe_name_81", "ana_24_i16"]
    if output == "vec1_qrow":
        node.op_type = "Cast"
        del node.attribute[:]
        node.attribute.extend([helper.make_attribute("to", TensorProto.INT8)])
    if output == "vec1_qcol":
        node.output[0] = "ana_qcol_i16"
        extra.append(helper.make_node("Cast", ["ana_qcol_i16"], ["vec1_qcol"],
                                      to=TensorProto.INT8))

    pixel_outputs = {
        f"vec{branch}_{name}"
        for branch in (1, 2)
        for name in ("pdiv", "prow", "pcol", "phr", "pwc", "row_inner",
                     "chosen_r", "col_inner", "chosen_c")
    }
    if output in pixel_outputs:
        pixel_inputs = dict(pixel_boundary)
        pixel_inputs.update({boundary[source]: target
                             for source, target in pixel_boundary.items()})
        node.input[:] = [pixel_inputs.get(value, value) for value in node.input]
    if output in {"vec1_target_r", "vec1_target_c", "vec2_target_r", "vec2_target_c"}:
        node.input[:] = [
            f"ana_vec{output[3]}_chosen_{'r' if output.endswith('_r') else 'c'}_i8"
            if value.startswith(f"vec{output[3]}_chosen_") else value
            for value in node.input
        ]

    # Flattened indices reach 575, so widen just this two-op lookup subchain.
    if output.endswith("_flat") and "_a2_" in output or output.endswith("_flat") and "_a3_" in output:
        row = node.input[0]
        row16 = row + "_i16"
        if row16 not in flat_casts:
            extra.append(helper.make_node("Cast", [row], [row16], to=TensorProto.INT16))
            flat_casts.add(row16)
        node.input[:] = [row16, "ana_24_i16"]
    elif output.endswith("_flat_sum") and ("_a2_" in output or "_a3_" in output):
        col = node.input[1]
        col16 = col + "_i16"
        if col16 not in flat_casts:
            extra.append(helper.make_node("Cast", [col], [col16], to=TensorProto.INT16))
            flat_casts.add(col16)
        node.input[1] = col16
    nodes.append(node)

nodes.extend(extra)
del m.graph.node[:]
m.graph.node.extend(nodes)
m.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(0, np.int8), "ana_zero_i8"),
    numpy_helper.from_array(np.asarray(23, np.int8), "ana_23_i8"),
    numpy_helper.from_array(np.asarray(24, np.int8), "ana_24_i8"),
    numpy_helper.from_array(np.asarray(24, np.int16), "ana_24_i16"),
])

del m.graph.value_info[:]
m = topological_sort(m)
m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
# Dynamic Slice/Pad parameters prevent ONNX's fresh inference from recovering
# many dimensions that were already proven in the source model.  Restore those
# dimensions while retaining the newly inferred dtypes.
derived_shapes = dict(original_shapes)
for node in extra:
    if node.input[0] in derived_shapes:
        derived_shapes[node.output[0]] = derived_shapes[node.input[0]]
for value in m.graph.value_info:
    shape = derived_shapes.get(value.name)
    if shape is None:
        continue
    tensor_shape = value.type.tensor_type.shape
    del tensor_shape.dim[:]
    for size in shape:
        tensor_shape.dim.add().dim_value = size
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
