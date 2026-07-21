"""Replace task133 bbox projections with count + first-index geometry."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v164_task017_broadcast" / "task133.onnx"
OUT = Path(__file__).resolve().parent / "task133_count_index_renderer.onnx"


def init(name, value):
    return numpy_helper.from_array(np.asarray(value), name=name)


m = onnx.load(SRC)
original = list(m.graph.node)

head = [
    helper.make_node(
        "MaxPool", ["input"], ["spatial_max", "first_index"],
        kernel_shape=[30, 30],
    ),
    helper.make_node("Mod", ["first_index", "i900"], ["spatial_pos"]),
    helper.make_node("Div", ["spatial_pos", "i30"], ["top_i"]),
    helper.make_node("Mod", ["spatial_pos", "i30"], ["left_i"]),
    helper.make_node("Cast", ["top_i"], ["topf"], to=TensorProto.FLOAT16),
    helper.make_node("Cast", ["left_i"], ["leftf"], to=TensorProto.FLOAT16),
    helper.make_node("ReduceSum", ["input", "ax23"], ["count"], keepdims=1),
    helper.make_node("Cast", ["count"], ["counth"], to=TensorProto.FLOAT16),
    helper.make_node("Sqrt", ["counth"], ["hroot"]),
    helper.make_node("Floor", ["hroot"], ["H"]),
    helper.make_node("Equal", ["hroot", "H"], ["square_count"]),
    helper.make_node("Greater", ["H", "c0"], ["h_positive"]),
    helper.make_node("And", ["square_count", "h_positive"], ["eqhw"]),
    helper.make_node("Where", ["h_positive", "mask0", "qzp"], ["nz"]),
]

pattern_origin = [
    helper.make_node("Cast", ["pbm"], ["pselector"], to=TensorProto.FLOAT),
    helper.make_node(
        "Einsum", ["input", "pselector"], ["p_rows"],
        equation="bchw,bcij->bh",
    ),
    helper.make_node(
        "Einsum", ["input", "pselector"], ["p_cols"],
        equation="bchw,bcij->bw",
    ),
    helper.make_node("Greater", ["p_rows", "zero32"], ["p_rows_present"]),
    helper.make_node("Greater", ["p_cols", "zero32"], ["p_cols_present"]),
    helper.make_node("Cast", ["p_rows_present"], ["p_rows_u8"],
                     to=TensorProto.UINT8),
    helper.make_node("Cast", ["p_cols_present"], ["p_cols_u8"],
                     to=TensorProto.UINT8),
    helper.make_node("ArgMax", ["p_rows_u8"], ["Pt_i"],
                     axis=1, keepdims=0),
    helper.make_node("ArgMax", ["p_cols_u8"], ["Pl_i"],
                     axis=1, keepdims=0),
    helper.make_node("Squeeze", ["Pt_i", "axis0"], ["Pt_i_s"]),
    helper.make_node("Squeeze", ["Pl_i", "axis0"], ["Pl_i_s"]),
    helper.make_node("Cast", ["Pt_i_s"], ["Pt_s"], to=TensorProto.FLOAT16),
    helper.make_node("Cast", ["Pl_i_s"], ["Pl_s"], to=TensorProto.FLOAT16),
]
dispersion_selector = [
    helper.make_node("Einsum", ["input", "coord"], ["row_sum"],
                     equation="bchw,h->bc"),
    helper.make_node("Einsum", ["input", "coord2"], ["row_sq_sum"],
                     equation="bchw,h->bc"),
    helper.make_node("Einsum", ["input", "coord"], ["col_sum"],
                     equation="bchw,w->bc"),
    helper.make_node("Einsum", ["input", "coord2"], ["col_sq_sum"],
                     equation="bchw,w->bc"),
    helper.make_node("Reshape", ["count", "sh10"], ["count10f"]),
    helper.make_node("Add", ["row_sq_sum", "col_sq_sum"], ["spatial_sq_sum"]),
    helper.make_node("Mul", ["count10f", "spatial_sq_sum"], ["weighted_sq_sum"]),
    helper.make_node("Mul", ["row_sum", "row_sum"], ["row_sum_sq"]),
    helper.make_node("Mul", ["col_sum", "col_sum"], ["col_sum_sq"]),
    helper.make_node("Add", ["row_sum_sq", "col_sum_sq"], ["centroid_term"]),
    helper.make_node("Sub", ["weighted_sq_sum", "centroid_term"], ["dispersion"]),
    helper.make_node("Mul", ["dispersion", "nonbg10f"], ["dispersion_score"]),
    helper.make_node("ReduceMax", ["dispersion_score", "axis1"],
                     ["dispersion_max"], keepdims=1),
    helper.make_node("Equal", ["dispersion_score", "dispersion_max"],
                     ["mb10"]),
    helper.make_node("Unsqueeze", ["mb10", "ax23"], ["mb"]),
]
tail = (
    original[19:32] + dispersion_selector + original[36:59]
    + pattern_origin + original[63:]
)
scode_index = next(
    index for index, node in enumerate(tail) if "scode" in node.output
)
tail[scode_index].input[0] = "shp_valid"
tail.insert(
    scode_index,
    helper.make_node("Mul", ["shp0", "nz"], ["shp_valid"]),
)
for node in tail:
    for index, name in enumerate(node.input):
        if name == "Wd":
            node.input[index] = "H"
        elif name == "sprite_scode":
            node.input[index] = "scode"

inits = list(m.graph.initializer)
inits.extend([
    init("i900", np.array(900, dtype=np.int64)),
    init("i30", np.array(30, dtype=np.int64)),
    init("axis0", np.array([0], dtype=np.int64)),
    init("axis1", np.array([1], dtype=np.int64)),
    init("coord", np.arange(30, dtype=np.float32)),
    init("coord2", np.arange(30, dtype=np.float32) ** 2),
    init("shape_b10", np.array([1, 10], dtype=np.int64)),
    init("shape_b1011", np.array([1, 10, 1, 1], dtype=np.int64)),
    init("nonbg10f", np.array([[0] + [1] * 9], dtype=np.float32)),
    init("zero32", np.array(0, dtype=np.float32)),
])
needed = {"output"}
nodes = head + tail
keep = []
for node in reversed(nodes):
    if any(output in needed for output in node.output):
        keep.append(node)
        needed.update(name for name in node.input if name)
keep.reverse()
used = {name for node in keep for name in node.input}
inits = [value for value in inits if value.name in used]

del m.graph.node[:]
m.graph.node.extend(keep)
del m.graph.initializer[:]
m.graph.initializer.extend(inits)
onnx.checker.check_model(m, full_check=True)
onnx.save(m, OUT)
print(OUT)
