#!/usr/bin/env python3
"""Guard V9 task161's interior-count selector by the exact endpoint count."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(__file__).resolve().parent
OUT.mkdir(exist_ok=True)
model = onnx.load(ROOT / "external/neurogolf_v9_models/task161.onnx")

nodes = []
for node in model.graph.node:
    if node.output == ["selC"]:
        nodes.extend([
            node,
            helper.make_node("Einsum", ["input"], ["total"], equation="bkrc->bk"),
            helper.make_node("Equal", ["total", "four"], ["total4"]),
            helper.make_node("And", ["selC", "total4"], ["protected"]),
        ])
    else:
        for index, name in enumerate(node.input):
            if name == "selC":
                node.input[index] = "protected"
        nodes.append(node)

del model.graph.node[:]
model.graph.node.extend(nodes)
model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(4, np.float32), "four")
])
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUT / "task161_v9_total4_guard.onnx")

# A laser's four endpoints always contain at least one repeated row: the two
# horizontal endpoints themselves, or the shared top/bottom rows of two
# vertical lasers.  Accidental four-pixel colors usually have four distinct
# rows.  This stays well below the requested cost ceiling and is tested as an
# intermediate guard before adding any column statistic.
row_model = onnx.ModelProto.FromString(model.SerializeToString())
row_nodes = []
for node in row_model.graph.node:
    if node.output == ["protected"]:
        node.output[0] = "count_guard"
        row_nodes.extend([
            node,
            helper.make_node("Einsum", ["input", "input"], ["row_collision"],
                             equation="bkrc,bkrz->bk"),
            helper.make_node("Greater", ["row_collision", "five"], ["row_ok"]),
            helper.make_node("And", ["count_guard", "row_ok"], ["protected"]),
        ])
    else:
        row_nodes.append(node)
del row_model.graph.node[:]
row_model.graph.node.extend(row_nodes)
row_model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(5, np.float32), "five")
])
del row_model.graph.value_info[:]
row_model = onnx.shape_inference.infer_shapes(row_model, strict_mode=True)
onnx.checker.check_model(row_model, full_check=True)
onnx.save(row_model, OUT / "task161_v9_total4_row_guard.onnx")

# Balanced structural guard: every legal pair of laser lines has row and
# column squared-multiplicity scores >= 6 (6 for perpendicular, 8 for
# parallel).  Requiring both removes the total-count branch, so it remains
# below 400 cost while rejecting one-dimensional accidental collisions.
struct_model = onnx.load(ROOT / "external/neurogolf_v9_models/task161.onnx")
struct_nodes = []
for node in struct_model.graph.node:
    if node.output == ["selC"]:
        struct_nodes.extend([
            node,
            helper.make_node("Einsum", ["input", "input"], ["row_collision"],
                             equation="bkrc,bkrz->bk"),
            helper.make_node("Einsum", ["input", "input"], ["col_collision"],
                             equation="bkrc,bkzc->bk"),
            helper.make_node("Greater", ["row_collision", "five"], ["row_ok"]),
            helper.make_node("Greater", ["col_collision", "five"], ["col_ok"]),
            helper.make_node("And", ["row_ok", "col_ok"], ["structure_ok"]),
            helper.make_node("And", ["selC", "structure_ok"], ["protected"]),
        ])
    else:
        for index, name in enumerate(node.input):
            if name == "selC":
                node.input[index] = "protected"
        struct_nodes.append(node)
del struct_model.graph.node[:]
struct_model.graph.node.extend(struct_nodes)
struct_model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(5, np.float32), "five")
])
del struct_model.graph.value_info[:]
struct_model = onnx.shape_inference.infer_shapes(struct_model, strict_mode=True)
onnx.checker.check_model(struct_model, full_check=True)
onnx.save(struct_model, OUT / "task161_v9_bicollision_guard.onnx")

# Total count is exact for the laser color and lets us remove the 30-parameter
# interior mask altogether.  Combined with both collision lower bounds this
# is materially stronger than the public interior-count heuristic.
total_struct = onnx.load(ROOT / "external/neurogolf_v9_models/task161.onnx")
total_nodes = []
for node in total_struct.graph.node:
    if node.output == ["gp"]:
        total_nodes.append(helper.make_node("Einsum", ["input"], ["total"],
                                            equation="bkrc->bk"))
    elif node.output == ["selC"]:
        node.input[0] = "total"
        node.input[1] = "four"
        node.output[0] = "total4"
        total_nodes.extend([
            node,
            helper.make_node("Einsum", ["input", "input"], ["row_collision"],
                             equation="bkrc,bkrz->bk"),
            helper.make_node("Einsum", ["input", "input"], ["col_collision"],
                             equation="bkrc,bkzc->bk"),
            helper.make_node("Greater", ["row_collision", "five"], ["row_ok"]),
            helper.make_node("Greater", ["col_collision", "five"], ["col_ok"]),
            helper.make_node("And", ["row_ok", "col_ok"], ["structure_ok"]),
            helper.make_node("And", ["total4", "structure_ok"], ["protected"]),
        ])
    else:
        for index, name in enumerate(node.input):
            if name == "selC":
                node.input[index] = "protected"
        total_nodes.append(node)
del total_struct.graph.node[:]
total_struct.graph.node.extend(total_nodes)
for index in range(len(total_struct.graph.initializer) - 1, -1, -1):
    if total_struct.graph.initializer[index].name == "w":
        del total_struct.graph.initializer[index]
total_struct.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(4, np.float32), "four"),
    numpy_helper.from_array(np.asarray(5, np.float32), "five"),
])
del total_struct.graph.value_info[:]
total_struct = onnx.shape_inference.infer_shapes(total_struct, strict_mode=True)
onnx.checker.check_model(total_struct, full_check=True)
onnx.save(total_struct, OUT / "task161_v9_total4_bicollision.onnx")

# Among the rare case where a noise color also occurs exactly four times, a
# convex separable coordinate moment strongly favors the laser endpoints on
# the true bottom/right borders.  ArgMax materializes only one int64 scalar.
moment_model = onnx.load(ROOT / "external/neurogolf_v9_models/task161.onnx")
moment_nodes = []
for node in moment_model.graph.node:
    if node.output == ["gp"]:
        moment_nodes.append(helper.make_node("Einsum", ["input"], ["total"],
                                             equation="bkrc->bk"))
    elif node.output == ["selC"]:
        node.input[0] = "total"
        node.input[1] = "four"
        node.output[0] = "total4"
        moment_nodes.extend([
            node,
            helper.make_node("Einsum", ["input", "moment_w", "moment_w"],
                             ["moment"], equation="bkrc,r,c->bk"),
            helper.make_node("Where", ["total4", "moment", "ne0"], ["score"]),
            helper.make_node("ArgMax", ["score"], ["best"], axis=1, keepdims=1),
            helper.make_node("Equal", ["best", "levels"], ["protected"]),
        ])
    else:
        for index, name in enumerate(node.input):
            if name == "selC":
                node.input[index] = "protected"
        moment_nodes.append(node)
del moment_model.graph.node[:]
moment_model.graph.node.extend(moment_nodes)
for index in range(len(moment_model.graph.initializer) - 1, -1, -1):
    if moment_model.graph.initializer[index].name == "w":
        del moment_model.graph.initializer[index]
moment_w = np.expm1(0.5 * np.arange(30, dtype=np.float32))
moment_w /= moment_w[24]
moment_model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(4, np.float32), "four"),
    numpy_helper.from_array(moment_w, "moment_w"),
    numpy_helper.from_array(np.arange(10, dtype=np.int64).reshape(1, 10), "levels"),
])
del moment_model.graph.value_info[:]
moment_model = onnx.shape_inference.infer_shapes(moment_model, strict_mode=True)
onnx.checker.check_model(moment_model, full_check=True)
onnx.save(moment_model, OUT / "task161_v9_total4_moment_argmax.onnx")

# Exact count candidates plus collision winner, with BOOL OneHot avoiding the
# ten-element integer levels table normally needed after ArgMax.
winner_model = onnx.ModelProto.FromString(model.SerializeToString())
winner_nodes = []
for node in winner_model.graph.node:
    if node.output == ["protected"]:
        node.output[0] = "candidate"
        winner_nodes.extend([
            node,
            helper.make_node("Einsum", ["input", "input"], ["row_collision"],
                             equation="bkrc,bkrz->bk"),
            helper.make_node("Where", ["candidate", "row_collision", "ne0"],
                             ["winner_score"]),
            helper.make_node("ArgMax", ["winner_score"], ["best"], axis=1,
                             keepdims=0),
            helper.make_node("OneHot", ["best", "depth10", "bool_values"],
                             ["protected"], axis=-1),
        ])
    else:
        winner_nodes.append(node)
del winner_model.graph.node[:]
winner_model.graph.node.extend(winner_nodes)
winner_model.graph.initializer.extend([
    numpy_helper.from_array(np.asarray(10, np.int64), "depth10"),
    numpy_helper.from_array(np.asarray([False, True], np.bool_), "bool_values"),
])
del winner_model.graph.value_info[:]
winner_model = onnx.shape_inference.infer_shapes(winner_model, strict_mode=True)
onnx.checker.check_model(winner_model, full_check=True)
onnx.save(winner_model, OUT / "task161_v9_count_collision_boolhot.onnx")

# Cheapest practical disambiguator: retain V9's interior-count candidate set,
# then choose the candidate with the strongest bottom/right coordinate moment.
interior_moment = onnx.load(ROOT / "external/neurogolf_v9_models/task161.onnx")
im_nodes = []
for node in interior_moment.graph.node:
    if node.output == ["selC"]:
        node.output[0] = "candidate"
        im_nodes.extend([
            node,
            helper.make_node("Einsum", ["input", "moment_w", "moment_w"],
                             ["moment"], equation="bkrc,r,c->bk"),
            helper.make_node("Where", ["candidate", "moment", "ne0"], ["score"]),
            helper.make_node("ArgMax", ["score"], ["best"], axis=1, keepdims=1),
            helper.make_node("Equal", ["best", "levels"], ["protected"]),
        ])
    else:
        for index, name in enumerate(node.input):
            if name == "selC":
                node.input[index] = "protected"
        im_nodes.append(node)
del interior_moment.graph.node[:]
interior_moment.graph.node.extend(im_nodes)
interior_moment.graph.initializer.extend([
    numpy_helper.from_array(moment_w, "moment_w"),
    numpy_helper.from_array(np.arange(10, dtype=np.int64).reshape(1, 10), "levels"),
])
del interior_moment.graph.value_info[:]
interior_moment = onnx.shape_inference.infer_shapes(interior_moment, strict_mode=True)
onnx.checker.check_model(interior_moment, full_check=True)
onnx.save(interior_moment, OUT / "task161_v9_interior2_moment_argmax.onnx")

for constant in (1.0, 10.0, 100.0, 1000.0):
    shifted = onnx.ModelProto.FromString(interior_moment.SerializeToString())
    init = next(item for item in shifted.graph.initializer if item.name == "moment_w")
    init.CopyFrom(numpy_helper.from_array(moment_w + np.float32(constant), "moment_w"))
    label = str(int(constant))
    onnx.save(shifted, OUT / f"task161_v9_interior2_shiftmoment_c{label}.onnx")

for edge in (0.1, 1.0, 10.0, 100.0, 1000.0):
    edged = onnx.ModelProto.FromString(interior_moment.SerializeToString())
    edge_w = moment_w.copy()
    edge_w[0] = np.float32(edge)
    init = next(item for item in edged.graph.initializer if item.name == "moment_w")
    init.CopyFrom(numpy_helper.from_array(edge_w, "moment_w"))
    label = str(edge).replace(".", "p")
    onnx.save(edged, OUT / f"task161_v9_interior2_edgemoment_e{label}.onnx")
