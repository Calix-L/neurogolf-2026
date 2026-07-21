#!/usr/bin/env python3
"""task066: replace the dense FLOAT label plane with cyan row/column bitsets."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v315_safe080_182" / "task066.onnx"
OUT = Path(__file__).with_name("task066_bitset_queries.onnx")

base = onnx.load(SRC)
old = list(base.graph.node)
nodes = []


def n(op, inputs, output, **attrs):
    nodes.append(helper.make_node(op, inputs, [output], name=output, **attrs))
    return output


# Endpoint minima are exact truncations of the half-coordinate sums of each
# adjacent two-pixel marker.  The red row half-sum is integral exactly in the
# horizontal orientation and half-integral in the vertical orientation.
for color, tag in (("sel2_direct", "2"), ("sel3_direct", "3")):
    for axis, equation in (("r", "bchw,c,h->"), ("c", "bchw,c,w->")):
        f = n("Einsum", ["input", color, "half_coords"], f"{axis}{tag}f_direct",
              equation=equation)
        n("Cast", [f], f"{axis}{tag}o", to=TensorProto.INT32)
n("Cast", ["r2o"], "r2o_float", to=TensorProto.FLOAT)
n("Equal", ["r2f_direct", "r2o_float"], "is_h_19")
n("Cast", ["is_h_19"], "orient_u32", to=TensorProto.UINT32)
n("Sub", ["zero_u32", "orient_u32"], "orient_mask")
n("BitwiseXor", ["orient_mask", "allones_u32"], "orient_not_mask")

# Normalize coordinates exactly as the established graph.
for out, a, b in (
    ("r2_30", "r2o", "c2o"), ("c2_34", "c2o", "r2o"),
    ("r3_32", "r3o", "c3o"), ("c3_36", "c3o", "r3o"),
):
    n("Where", ["is_h_19", a, b], out)
for source, out in (
    ("r2_30", "r2_u"), ("c2_34", "c2_u"),
    ("r3_32", "r3_u"), ("c3_36", "c3_u"),
):
    n("Cast", [source], out, to=TensorProto.UINT8)

# Pack the first 20 cyan cells of every row/column in a precisely representable
# FLOAT integer, then cast to UINT32.  All sums are below 2**20.
row30f = n("Einsum", ["input", "sel8_direct", "pack_weights"], "rowbits30f",
           equation="bchw,c,w->bh")
row20f = n("Slice", [row30f, "slice0", "slice20", "slice_axis1"], "rowbits20f")
n("Cast", [row20f], "rowbits", to=TensorProto.UINT32)
col30f = n("Einsum", ["input", "sel8_direct", "pack_weights"], "colbits30f",
           equation="bchw,c,h->bw")
col20f = n("Slice", [col30f, "slice0", "slice20", "slice_axis1"], "colbits20f")
n("Cast", [col20f], "colbits", to=TensorProto.UINT32)

def select_packed(prefix, h_index, v_index):
    h = n("Gather", ["rowbits", h_index], prefix + "_h", axis=1)
    v = n("Gather", ["colbits", v_index], prefix + "_v", axis=1)
    hp = n("BitwiseAnd", [h, "orient_mask"], prefix + "_hp")
    vp = n("BitwiseAnd", [v, "orient_not_mask"], prefix + "_vp")
    return n("BitwiseOr", [hp, vp], prefix + "_packed")


def unpack_bits(prefix, selected):
    chosen = n("BitwiseAnd", [selected, "bit_masks_4d"], prefix + "_selected")
    return n("Greater", [chosen, "zero_u32"], prefix)


row2_packed = select_packed("row2_b", "r2o", "c2o")
row3_packed = select_packed("row3_b", "r3o", "c3o")
row3_left = n("BitShift", [row3_packed, "shift_one_u32"], "row3_left",
              direction="LEFT")
row3_right = n("BitShift", [row3_packed, "shift_one_u32"], "row3_right",
               direction="RIGHT")
row3_near_lr = n("BitwiseOr", [row3_left, row3_right], "row3_near_lr")
row3_near = n("BitwiseOr", [row3_packed, row3_near_lr], "row3_near_packed")
unpack_bits("near8_74", row3_near)

# Prefix bitmasks give the same inclusive-cumsum equality test without ever
# expanding either queried cyan row to INT32.
def interval_clear(prefix, packed, coordinate):
    at_coord = n("Gather", ["prefix_masks", coordinate], prefix + "_prefix_at",
                 axis=2)
    interval = n("BitwiseXor", ["prefix_masks", at_coord], prefix + "_interval")
    hits = n("BitwiseAnd", [interval, packed], prefix + "_hits")
    return n("Equal", [hits, "zero_u32"], prefix + "_clear")


row2_clear = interval_clear("row2", row2_packed, "c2_34")
row3_clear = interval_clear("row3", row3_packed, "c3_36")
n("And", [row2_clear, row3_clear], "no_h8_62")

# Keep the established adjacent-row selection.
nodes.extend(old[45:49])

# Query the dynamically adjacent endpoint row/column from the bitsets.
adj_packed = select_packed("adj8_80", "adj_79", "adj_79")
unpack_bits("adj8_80", adj_packed)

# Keep construction of the inclusive endpoint-row band.
nodes.extend(old[53:58])

# Pack the band itself, select canonical column bitsets, and test for cyan
# occupancy without ever materializing a 20x20 label plane.
rhi_i32 = n("Cast", ["rhi_84"], "rhi_i32", to=TensorProto.INT32)
rlo_i32 = n("Cast", ["rlo_83"], "rlo_i32", to=TensorProto.INT32)
prefix_hi = n("Gather", ["prefix_masks", rhi_i32], "band_prefix_hi", axis=2)
prefix_lo = n("Gather", ["prefix_masks", rlo_i32], "band_prefix_lo", axis=2)
band_exclusive = n("BitwiseXor", [prefix_hi, prefix_lo], "band_exclusive")
band_first = n("Gather", ["bit_masks_4d", rlo_i32], "band_first", axis=2)
n("BitwiseOr", [band_exclusive, band_first], "band_bits")
n("BitwiseAnd", ["colbits", "orient_mask"], "axis_bits_h")
n("BitwiseAnd", ["rowbits", "orient_not_mask"], "axis_bits_v")
n("BitwiseOr", ["axis_bits_h", "axis_bits_v"], "axis_bits")
n("BitwiseAnd", ["axis_bits", "band_bits"], "band_hits")
n("Equal", ["band_hits", "zero_u32"], "clear_cyan")

# Both colored marker pairs lie on the two inclusive band endpoints, so their
# four canonical columns are occupied without needing another image bitset.
for tag, coord in (("2", "c2_u"), ("3", "c3_u")):
    cp1 = n("Add", [coord, "one_u8"], f"c{tag}p1_obstacle")
    clipped = n("Clip", ["cols_i", coord, cp1], f"marker{tag}_clip")
    n("Equal", [clipped, "cols_i"], f"marker{tag}_axis")
n("Or", ["marker2_axis", "marker3_axis"], "marker_axis")
n("Not", ["marker_axis"], "not_marker_axis")
n("And", ["clear_cyan", "not_marker_axis"], "clear_col_92")

# Turn selection and compact route rasterization are unchanged.
nodes.extend(old[63:])

initializers = list(base.graph.initializer)
half = np.arange(30, dtype=np.float32) / 2
pack = np.array([2**i if i < 20 else 0 for i in range(30)], np.float32)
bit_masks = np.array([2**i for i in range(20)], np.uint32)
prefix_masks = np.array([2**(i + 1) - 1 for i in range(20)], np.uint32)
initializers.extend([
    numpy_helper.from_array(np.eye(10, dtype=np.float32)[2], "sel2_direct"),
    numpy_helper.from_array(np.eye(10, dtype=np.float32)[3], "sel3_direct"),
    numpy_helper.from_array(np.eye(10, dtype=np.float32)[8], "sel8_direct"),
    numpy_helper.from_array(half, "half_coords"),
    numpy_helper.from_array(pack, "pack_weights"),
    numpy_helper.from_array(np.array([0], np.int64), "slice0"),
    numpy_helper.from_array(np.array([20], np.int64), "slice20"),
    numpy_helper.from_array(np.array([1], np.int64), "slice_axis1"),
    numpy_helper.from_array(bit_masks.reshape(1, 1, 20), "bit_masks_4d"),
    numpy_helper.from_array(prefix_masks.reshape(1, 1, 20), "prefix_masks"),
    numpy_helper.from_array(np.array(0, np.uint32), "zero_u32"),
    numpy_helper.from_array(np.array(0xFFFFFFFF, np.uint32), "allones_u32"),
    numpy_helper.from_array(np.array(1, np.uint32), "shift_one_u32"),
])

used = {value for node in nodes for value in node.input if value}
initializers = [x for x in initializers if x.name in used]
graph = helper.make_graph(
    nodes, "task066_bitset_queries",
    [helper.make_tensor_value_info("input", TensorProto.FLOAT, [1, 10, 30, 30])],
    [helper.make_tensor_value_info("output", TensorProto.FLOAT, [1, 10, 30, 30])],
    initializers,
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)], ir_version=10)
onnx.checker.check_model(model, full_check=True)
OUT.parent.mkdir(parents=True, exist_ok=True)
onnx.save(model, OUT)
print(OUT)
