#!/usr/bin/env python3
"""Fuse task173's three missing-center projections and use max scatter."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


SOURCE = Path("tmp_v262_exact_rolling/task173.onnx")
OUTPUT = Path("candidate_task173_fused_projection.onnx")


model = onnx.load(SOURCE)
old = list(model.graph.node)
nodes = list(old[:72])
nodes.extend(
    [
        helper.make_node("Cast", ["pofam"], ["pofami"], to=TensorProto.INT32),
        helper.make_node("Gather", ["projection_partner", "pofami"], ["partner_off"], axis=0),
        helper.make_node("Gather", ["projection_dest", "pofami"], ["center_off"], axis=0),
        helper.make_node("Add", ["pos", "partner_off"], ["partner_pos"]),
        helper.make_node("Gather", ["gf", "partner_pos"], ["partner_col"], axis=0),
        helper.make_node("Equal", ["partner_col", "pcol"], ["partner_equal"]),
        helper.make_node("Greater", ["pofam", "u0"], ["projection_family_ok"]),
        helper.make_node("And", ["partner_equal", "projection_family_ok"], ["projection_ok"]),
        helper.make_node("Where", ["projection_ok", "pcen", "u0"], ["projection_col"]),
        helper.make_node("Add", ["pos", "center_off"], ["projection_pos"]),
        helper.make_node("Concat", ["dstampf", "projection_pos"], ["fdest"], axis=0),
        helper.make_node("Concat", ["supdf", "projection_col"], ["fcol"], axis=0),
        helper.make_node(
            "ScatterElements", ["gf", "fdest", "fcol"], ["outflat"],
            axis=0, reduction="max",
        ),
    ]
)
nodes.extend(old[96:])
del model.graph.node[:]
model.graph.node.extend(nodes)

# Family codes: 1=X, 2=plus, 3=horizontal, 4=vertical.
model.graph.initializer.extend(
    [
        numpy_helper.from_array(
            np.asarray([0, -596, -648, -648, -598], np.int32),
            "projection_partner",
        ),
        numpy_helper.from_array(
            np.asarray([0, -623, -649, -649, -624], np.int32),
            "projection_dest",
        ),
    ]
)
used = {name for node in model.graph.node for name in node.input if name}
kept = [x for x in model.graph.initializer if x.name in used]
del model.graph.initializer[:]
model.graph.initializer.extend(kept)
del model.graph.value_info[:]
model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
onnx.checker.check_model(model, full_check=True)
onnx.save(model, OUTPUT)
print(OUTPUT)
