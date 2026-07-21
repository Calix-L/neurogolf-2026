#!/usr/bin/env python3
"""Build compact task219 candidates by narrowing the binary matcher to uint8.

The source solver keeps its binary image/pattern matching path in fp16 and casts
the four candidate patterns back to uint8 for stamping.  This rewrite keeps the
path in uint8 throughout.  The four scalar Einsum dot products in every matching
block are replaced either by a broadcast Mul/ReduceSum pair or by an integer
matrix multiplication.
"""
from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v119/task219.onnx"
OUT = ROOT / "solvers_agent_task219_u8batch"


def replace_inputs(nodes, mapping):
    for node in nodes:
        for i, name in enumerate(node.input):
            while name in mapping:
                name = mapping[name]
            node.input[i] = name


def narrow_common(model):
    # These are the only floating constants in the binary matching path.
    replacements = {
        "k_56": np.zeros((3, 1), np.uint8),
        "k_57": np.zeros((3, 2), np.uint8),
    }
    for i, init in enumerate(model.graph.initializer):
        if init.name in replacements:
            model.graph.initializer[i].CopyFrom(
                numpy_helper.from_array(replacements[init.name], init.name)
            )

    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1], np.uint8), "k_one_u8")
    )

    # CumSum does not accept uint8, so retain the tiny fp16 row-label chain.
    # All image gathers and pattern matching can nevertheless read the original
    # uint8 padded bitmap.  A uint8 row occupancy vector feeds the matcher.
    nodes0 = list(model.graph.node)
    row_reduce = next(n for n in nodes0 if "squ_12" in n.output)
    row_reduce_u8 = onnx.NodeProto()
    row_reduce_u8.CopyFrom(row_reduce)
    row_reduce_u8.input[0] = "r7u8p"
    row_reduce_u8.output[0] = "squ_12_u8"
    for node in nodes0:
        if node.op_type == "Gather":
            for i, name in enumerate(node.input):
                if name == "pad_9":
                    node.input[i] = "r7u8p"
                elif name == "squ_12":
                    node.input[i] = "squ_12_u8"
        if "con_45" in node.output:
            for i, name in enumerate(node.input):
                if name == "k_21":
                    node.input[i] = "k_one_u8"
    nodes0.insert(nodes0.index(row_reduce) + 1, row_reduce_u8)

    # The four *_u8b values and the boundary cast become redundant once their
    # sources are already uint8.
    bypass = {
        "con_62_u8b": "con_62",
        "con_67_u8b": "con_67",
        "mul_48_u8b": "mul_48",
        "con_72_u8b": "con_72",
        "red_236_fp16_boundary": "red_236",
    }
    drop_outputs = set(bypass)
    kept = [n for n in nodes0 if not any(o in drop_outputs for o in n.output)]
    replace_inputs(kept, bypass)
    del model.graph.node[:]
    model.graph.node.extend(kept)
    return model


GROUPS = [
    (["red_193", "red_197", "red_201", "red_205"], "gat_189", "con_210"),
    (["red_345", "red_349", "red_353", "red_357"], "gat_316", "con_362"),
    (["red_501", "red_509"], "gat_468", "con_514"),
    (["red_269", "red_273", "red_277", "red_281"], "gat_265", "con_286"),
]


def flatten_pattern_bank(model):
    """Store the four 3x10 patterns directly as a [30,4] matrix.

    It remains equally cheap to gather a selected pattern for stamping, while
    MatMulInteger can consume it directly with no Flatten/Transpose copies.
    """
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array([30, 1], np.int64), "shape_30_1"),
        numpy_helper.from_array(np.array([3, 10], np.int64), "shape_3_10"),
    ])
    bank_inputs = {"u78_0", "u78_1", "u78_2", "u78_3"}
    select_outputs = {"gat_213", "gat_365", "gat_517", "gat_289"}
    for node in model.graph.node:
        if any(o in bank_inputs for o in node.output):
            node.op_type = "Reshape"
            del node.attribute[:]
            del node.input[1:]
            node.input.append("shape_30_1")
        elif "con_78_i8" in node.output:
            # Four [30,1] matrices -> the [30,4] dynamic pattern bank.
            for attr in node.attribute:
                if attr.name == "axis":
                    attr.i = 1
        elif any(o in select_outputs for o in node.output):
            for attr in node.attribute:
                if attr.name == "axis":
                    attr.i = 1
            if not any(a.name == "axis" for a in node.attribute):
                node.attribute.append(helper.make_attribute("axis", 1))
        elif node.op_type == "Squeeze" and any(x in select_outputs for x in node.input):
            node.op_type = "Reshape"
            del node.attribute[:]
            del node.input[1:]
            node.input.append("shape_3_10")
    return model


def batch_mul_reduce(model):
    """Replace each complete 4-Einsum block with Mul + ReduceSum.

    The 2-Einsum block intentionally remains scalar because it compares only
    patterns 1 and 3, not all four candidates.
    """
    remove = set()
    inserts = {}
    nodes = list(model.graph.node)
    for reds, target, concat_out in GROUPS:
        if len(reds) != 4:
            continue
        redset = set(reds)
        # Remove the four Einsums and the four Unsqueezes + Concat consuming them.
        idxs = []
        for i, n in enumerate(nodes):
            if any(o in redset for o in n.output) or any(x in redset for x in n.input):
                remove.add(i); idxs.append(i)
            if concat_out in n.output:
                remove.add(i); idxs.append(i)
        at = min(idxs)
        tag = concat_out
        inserts[at] = [
            helper.make_node("Mul", ["con_78_i8", target], [tag + "_prod"]),
            helper.make_node("ReduceSum", [tag + "_prod", "axes_12_i64"], [concat_out], keepdims=0),
        ]
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1, 2], np.int64), "axes_12_i64")
    )
    out = []
    for i, n in enumerate(nodes):
        out.extend(inserts.get(i, []))
        if i not in remove:
            out.append(n)
    del model.graph.node[:]
    model.graph.node.extend(out)
    return model


def batch_matmul(model):
    """Replace each complete 4-Einsum block with MatMulInteger."""
    nodes = list(model.graph.node)
    remove = set()
    inserts = {}
    # The dynamic candidate pattern bank is already laid out [30,4].
    first_at = None
    for reds, target, concat_out in GROUPS:
        redset = set(reds)
        idxs = []
        for i, n in enumerate(nodes):
            if any(o in redset for o in n.output) or any(x in redset for x in n.input):
                remove.add(i); idxs.append(i)
            if concat_out in n.output:
                remove.add(i); idxs.append(i)
        at = min(idxs)
        first_at = at if first_at is None else min(first_at, at)
        tag = concat_out
        score_name = concat_out if len(reds) == 4 else tag + "_score4"
        block = [
            helper.make_node("Flatten", [target], [tag + "_target_flat"], axis=0),
            helper.make_node("MatMulInteger", [tag + "_target_flat", "con_78_i8"], [tag + "_score2d"]),
            helper.make_node("Squeeze", [tag + "_score2d", "k_13"], [score_name]),
        ]
        if len(reds) != 4:
            block.append(helper.make_node("Gather", [tag + "_score4", "pattern_13_i64"], [concat_out]))
        inserts[at] = block
    model.graph.initializer.append(
        numpy_helper.from_array(np.array([1, 3], np.int64), "pattern_13_i64")
    )
    out = []
    for i, n in enumerate(nodes):
        out.extend(inserts.get(i, []))
        if i not in remove:
            out.append(n)
    del model.graph.node[:]
    model.graph.node.extend(out)
    return model


def scatter_stamps(model):
    """Replace Pad/Gather placement with max-reduction ScatterND canvases."""
    model.graph.initializer.extend([
        numpy_helper.from_array(np.array(14, np.int32), "row14_i32"),
        numpy_helper.from_array(np.array(15, np.int32), "row15_i32"),
    ])
    # final output: (updates, existing row-vector or scalar row source, old chain)
    specs = {
        "gat_227": ("squ_215", "add_188", {"pad_217", "sub_220", "add_221", "gat_227"}),
        "gat_379": ("squ_367_m", "add_315", {"pad_369", "sub_372", "add_373", "gat_379"}),
        "gat_531": ("squ_519_m", "add_467", {"pad_521", "sub_524", "add_525", "gat_531"}),
        "gat_303": ("squ_291_m", "add_264", {"pad_293", "sub_296", "add_297", "gat_303"}),
        "gat_455": ("squ_443_m", "uns_390", {"pad_445", "sub_448", "add_449", "gat_455"}),
    }
    # Chain the canvases, starting from the cyan input, so no 15x10 zero
    # initializer or final variadic Max is required.
    canvas_in = {
        "gat_227": "cyan8_c",
        "gat_379": "gat_227",
        "gat_531": "gat_379",
        "gat_303": "gat_531",
        "gat_455": "gat_303",
    }
    canvas_out = {k: k for k in specs}
    canvas_out["gat_455"] = "colour15"
    old_outputs = set().union(*(x[2] for x in specs.values())) | {"colour15"}

    # Keep cyan8 directly as [15,10] and let the final Pad operate on 2-D;
    # Equal broadcasts that result against the [1,10,1,1] channel labels.
    cyan_mul = next(n for n in model.graph.node if "cyan8_c" in n.output)
    cyan_mul.input[0] = "r7u8"
    for i, init in enumerate(model.graph.initializer):
        if init.name == "pad_out":
            model.graph.initializer[i].CopyFrom(
                numpy_helper.from_array(np.array([0, 0, 15, 20], np.int64), "pad_out")
            )
    out = []
    for node in model.graph.node:
        if node is cyan_mul:
            continue
        if "r7u8" in node.output:
            out.append(node)
            out.append(cyan_mul)
            continue
        matched = next((final for final, spec in specs.items() if final in node.output), None)
        if matched:
            updates, rows, _ = specs[matched]
            if matched == "gat_455":
                out.append(helper.make_node("Add", [rows, "k_31_i32"], [matched + "_rows3"]))
                rows = matched + "_rows3"
            # Original Pad/Gather quietly clipped stamps at the bottom edge.  A
            # Scatter index must be in range, so clamp the indices but zero the
            # updates whose original row was outside the 15-row canvas.
            out.append(helper.make_node("Less", [rows, "row15_i32"], [matched + "_valid_b"]))
            out.append(helper.make_node("Cast", [matched + "_valid_b"], [matched + "_valid_u8"], to=TensorProto.UINT8))
            out.append(helper.make_node("Unsqueeze", [matched + "_valid_u8", "k_11"], [matched + "_valid_2d"]))
            out.append(helper.make_node("Mul", [updates, matched + "_valid_2d"], [matched + "_updates_clip"]))
            out.append(helper.make_node("Clip", [rows, "", "row14_i32"], [matched + "_rows_clip"]))
            out.append(helper.make_node("Cast", [matched + "_rows_clip"], [matched + "_rows_i64"], to=TensorProto.INT64))
            out.append(helper.make_node("Unsqueeze", [matched + "_rows_i64", "k_11"], [matched + "_indices"]))
            out.append(helper.make_node(
                "ScatterND",
                [canvas_in[matched], matched + "_indices", matched + "_updates_clip"],
                [canvas_out[matched]], reduction="max"))
        if not any(o in old_outputs for o in node.output):
            out.append(node)
    del model.graph.node[:]
    model.graph.node.extend(out)
    return model


def save_variant(name, batcher=None, use_scatter=False):
    model = narrow_common(onnx.load(SOURCE))
    if batcher:
        if batcher is batch_matmul:
            model = flatten_pattern_bank(model)
        model = batcher(model)
    if use_scatter:
        model = scatter_stamps(model)
    used = {x for node in model.graph.node for x in node.input}
    kept_initializers = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)
    # The source contains inferred fp16 value_info records; after narrowing they
    # would incorrectly pin internal values to the old dtype in ORT.
    del model.graph.value_info[:]
    model.graph.name = "task219_" + name
    onnx.checker.check_model(model)
    OUT.mkdir(exist_ok=True)
    path = OUT / f"task219_{name}.onnx"
    onnx.save(model, path)
    if name == "u8_matmul_scatter":
        onnx.save(model, OUT / "task219.onnx")
    print(path)


if __name__ == "__main__":
    save_variant("u8_einsum")
    save_variant("u8_mulreduce", batch_mul_reduce)
    save_variant("u8_matmul", batch_matmul)
    save_variant("u8_matmul_scatter", batch_matmul, use_scatter=True)
