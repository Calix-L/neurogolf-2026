#!/usr/bin/env python3
"""Apply the count/dispersion head to the current compact task133 graph."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v244_exact_rolling" / "task133.onnx"
OUTPUT = Path(__file__).resolve().parent / "task133_current_direct.onnx"


def init(name, value):
    return numpy_helper.from_array(np.asarray(value), name=name)


def n(op, inputs, output, **attrs):
    return helper.make_node(op, inputs, [output], name=output, **attrs)


def build():
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    by_output = {node.output[0]: node for node in old if node.output}

    head = [
        helper.make_node("MaxPool", ["input"], ["spatial_max", "first_index"],
                         name="spatial_max", kernel_shape=[30, 30]),
        n("Mod", ["first_index", "task133_i900"], "spatial_pos"),
        n("Div", ["spatial_pos", "task133_i30"], "top_i"),
        n("Mod", ["spatial_pos", "task133_i30"], "left_i"),
        n("Cast", ["top_i"], "topf", to=TensorProto.FLOAT16),
        n("Cast", ["left_i"], "leftf", to=TensorProto.FLOAT16),
        n("ReduceSum", ["input", "ax23"], "count", keepdims=1),
        n("Cast", ["count"], "task133_counth", to=TensorProto.FLOAT16),
        n("Sqrt", ["task133_counth"], "task133_hroot"),
        n("Floor", ["task133_hroot"], "H"),
        n("Equal", ["task133_hroot", "H"], "eqhw"),
        n("Greater", ["H", "c0"], "cnt0"),
        n("Where", ["cnt0", "mask0", "qzp"], "nz"),
    ]

    dispersion = [
        n("Einsum", ["input", "task133_coord"], "task133_row_sum",
          equation="bchw,h->bc"),
        n("Einsum", ["input", "task133_coord2"], "task133_row_sq_sum",
          equation="bchw,h->bc"),
        n("Einsum", ["input", "task133_coord"], "task133_col_sum",
          equation="bchw,w->bc"),
        n("Einsum", ["input", "task133_coord2"], "task133_col_sq_sum",
          equation="bchw,w->bc"),
        n("Reshape", ["count", "sh10"], "task133_count10f"),
        n("Add", ["task133_row_sq_sum", "task133_col_sq_sum"],
          "task133_spatial_sq_sum"),
        n("Mul", ["task133_count10f", "task133_spatial_sq_sum"],
          "task133_weighted_sq_sum"),
        n("Mul", ["task133_row_sum", "task133_row_sum"],
          "task133_row_sum_sq"),
        n("Mul", ["task133_col_sum", "task133_col_sum"],
          "task133_col_sum_sq"),
        n("Add", ["task133_row_sum_sq", "task133_col_sum_sq"],
          "task133_centroid_term"),
        n("Sub", ["task133_weighted_sq_sum", "task133_centroid_term"],
          "task133_dispersion"),
        n("Mul", ["task133_dispersion", "task133_nonbg10f"],
          "task133_dispersion_score"),
        n("ReduceMax", ["task133_dispersion_score", "task133_axis1"],
          "task133_dispersion_max", keepdims=1),
        n("Equal", ["task133_dispersion_score", "task133_dispersion_max"],
          "task133_mb10"),
        n("Unsqueeze", ["task133_mb10", "ax23"], "mb"),
    ]

    pattern_origin = [
        n("Cast", ["pbm"], "task133_pselector", to=TensorProto.FLOAT),
        n("Einsum", ["input", "task133_pselector"], "task133_p_rows",
          equation="bchw,bcij->bh"),
        n("Einsum", ["input", "task133_pselector"], "task133_p_cols",
          equation="bchw,bcij->bw"),
        n("Greater", ["task133_p_rows", "task133_zero32"],
          "task133_p_rows_present"),
        n("Greater", ["task133_p_cols", "task133_zero32"],
          "task133_p_cols_present"),
        n("Cast", ["task133_p_rows_present"], "task133_p_rows_u8",
          to=TensorProto.UINT8),
        n("Cast", ["task133_p_cols_present"], "task133_p_cols_u8",
          to=TensorProto.UINT8),
        n("ArgMax", ["task133_p_rows_u8"], "task133_Pt_i", axis=1,
          keepdims=0),
        n("ArgMax", ["task133_p_cols_u8"], "task133_Pl_i", axis=1,
          keepdims=0),
        n("Squeeze", ["task133_Pt_i", "task133_axis0"], "task133_Pt_i_s"),
        n("Squeeze", ["task133_Pl_i", "task133_axis0"], "task133_Pl_i_s"),
        n("Cast", ["task133_Pt_i_s"], "task133_Pt_s", to=TensorProto.FLOAT16),
        n("Cast", ["task133_Pl_i_s"], "task133_Pl_s", to=TensorProto.FLOAT16),
        n("Sub", ["task133_Pt_s", "one"], "Ptm1"),
        n("Sub", ["task133_Pl_s", "one"], "Plm1"),
    ]

    removed = {
        "rowany", "colany", "top_i", "bot_i", "left_i", "right_i",
        "topf", "botf", "leftf", "rightf", "count", "Hm1", "Wm1",
        "eqhw", "H", "Wd", "cnt0", "nz", "area", "amax", "mb",
        "pbm_fp16", "Pt", "Pl", "Pt_s", "Pl_s", "Ptm1", "Plm1",
    }
    nodes = head
    inserted_dispersion = False
    inserted_pattern = False
    for raw in old:
        output = raw.output[0] if raw.output else ""
        if output in removed:
            if output == "mb" and not inserted_dispersion:
                nodes.extend(dispersion)
                inserted_dispersion = True
            if output == "Ptm1" and not inserted_pattern:
                nodes.extend(pattern_origin)
                inserted_pattern = True
            continue
        node = deepcopy(raw)
        for i, name in enumerate(node.input):
            if name == "Wd":
                node.input[i] = "H"
        # A zero-count color has sqrt(count)==floor(sqrt(count))==0 and can
        # inherit a spurious hit from padded/background gathers.  The old
        # direct prototype guarded shape validity with nz before assigning a
        # sprite code; retain the same exact guard in Boolean form.
        if output == "scode":
            nodes.append(n("And", ["shp0", "cnt0"], "task133_shp_valid"))
            node.input[0] = "task133_shp_valid"
        # Preserve the pcolor exclusion that the old cost-bound prototype
        # deliberately removed.  The existing scale-valid Where remains, and
        # this one extra 10-byte selection makes the direct head exact on its
        # known fresh collision family.
        if output == "sprite_scode":
            node.output[0] = "task133_sprite_scode_unmasked"
            nodes.append(node)
            nodes.append(n("Where", ["mb", "qzp", "task133_sprite_scode_unmasked"],
                           "sprite_scode"))
            continue
        nodes.append(node)
    assert inserted_dispersion and inserted_pattern

    inits = [deepcopy(value) for value in model.graph.initializer]
    inits.extend([
        init("task133_i900", np.array(900, np.int64)),
        init("task133_i30", np.array(30, np.int64)),
        init("task133_axis0", np.array([0], np.int64)),
        init("task133_axis1", np.array([1], np.int64)),
        init("task133_coord", np.arange(30, dtype=np.float32)),
        init("task133_coord2", np.arange(30, dtype=np.float32) ** 2),
        init("task133_nonbg10f", np.array([[0] + [1] * 9], np.float32)),
        init("task133_zero32", np.array(0, np.float32)),
    ])

    needed = {"output"}
    live = []
    for node in reversed(nodes):
        if any(name in needed for name in node.output):
            live.append(node)
            needed.update(name for name in node.input if name)
    live.reverse()
    used = {name for node in live for name in node.input if name}
    inits = [value for value in inits if value.name in used]

    del model.graph.node[:]
    model.graph.node.extend(live)
    del model.graph.initializer[:]
    model.graph.initializer.extend(inits)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    # Dynamic Pad values prevent symbolic inference from recovering the fixed
    # canvas shape.  The pads are constructed as [top,left,18-top,18-left]
    # around a 12x12 kernel, so every rendered canvas is exactly 30x30.
    known = {value.name: value for value in model.graph.value_info}
    for name in ["o0_render", "o1_render", "o2_render", "o3_render", "outgrid"]:
        replacement = helper.make_tensor_value_info(
            name, TensorProto.UINT8, [1, 1, 30, 30]
        )
        if name in known:
            index = next(i for i, value in enumerate(model.graph.value_info)
                         if value.name == name)
            model.graph.value_info[index].CopyFrom(replacement)
        else:
            model.graph.value_info.append(replacement)
    onnx.checker.check_model(model, full_check=True)
    return model


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
