"""Compact task014 dynamic Slice ends and spatial-only Pad vector."""
from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto

ROOT = Path(__file__).resolve().parents[1]
HERE = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v175_fastbatch" / "task014.onnx"
OUT = HERE / "task014_compact_dynamic_vectors.onnx"

m = onnx.load(SRC)
m.opset_import[0].version = 18
nodes = []
for node in m.graph.node:
    for i, name in enumerate(node.input):
        if name == "one_i32__narrow_i16":
            node.input[i] = "one_u8"
    out0 = node.output[0] if node.output else ""
    if out0 == "pads":
        nodes.append(helper.make_node(
            "Concat", ["zero_i64_2", "pad_end_h", "pad_end_w"], ["pads"],
            name="compact_spatial_pads", axis=0))
        continue
    if out0 == "padded":
        node.input.append("axes23")
        nodes.append(node)
        continue
    if node.op_type == "Cast" and out0 in {
        "rarest_idx_i32", "min_row_i32", "max_row_i32",
        "min_col_i32", "max_col_i32",
    }:
        node.attribute[0].i = TensorProto.UINT8
    nodes.append(node)
m.graph.ClearField("node")
m.graph.node.extend(nodes)

kept = []
for x in m.graph.initializer:
    if x.name == "zero_i64_4":
        continue
    if x.name == "one_i32__narrow_i16":
        continue
    kept.append(x)
m.graph.ClearField("initializer")
m.graph.initializer.extend(kept)

# Retain all source value_info and correct the sole changed intermediate shape.
for vi in m.graph.value_info:
    if vi.name == "pads":
        vi.type.tensor_type.shape.dim[0].dim_value = 4
    if vi.name in {
        "rarest_idx_i32", "min_row_i32", "max_row_i32",
        "min_col_i32", "max_col_i32", "rarest_flat", "rarest_end",
        "max_row_end", "max_col_end", "starts", "ends",
    }:
        vi.type.tensor_type.elem_type = TensorProto.UINT8

m = onnx.shape_inference.infer_shapes(m, strict_mode=True)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
