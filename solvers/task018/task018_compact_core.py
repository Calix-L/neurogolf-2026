#!/usr/bin/env python3
"""Compact exact task018 ROI graph without touching the shared baseline."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task018_roi" / "task018_roi_source_classifier.onnx"
OUTPUT = Path(__file__).with_name("task018_compact_core.onnx")


def initializer(model, name, value):
    model.graph.initializer.append(numpy_helper.from_array(np.asarray(value), name))


def build():
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)

    # TopK indices are at most 575.  Cast once to float16, then keep the four
    # source/clone selection vectors and sentinels narrow.
    topk = next(i for i, node in enumerate(nodes) if "sparse_c1_indices" in node.output)
    nodes.insert(
        topk + 1,
        helper.make_node(
            "Cast", ["sparse_c1_indices"], ["compact_c1_indices16"],
            to=TensorProto.FLOAT16,
        ),
    )
    initializer(model, "compact_pos16", np.array(4096, dtype=np.float16))
    initializer(model, "compact_neg16", np.array(-1, dtype=np.float16))
    for node in nodes:
        if node.op_type != "Where":
            continue
        if node.output and node.output[0] in {
            "sparse_clone_first_vec", "sparse_source_first_vec",
        }:
            node.input[1] = "compact_c1_indices16"
            node.input[2] = "compact_pos16"
        elif node.output and node.output[0] in {
            "sparse_clone_last_vec", "sparse_source_last_vec",
        }:
            node.input[1] = "compact_c1_indices16"
            node.input[2] = "compact_neg16"

    # Existing casts narrow the selected clone/source pairs to int16/int32 at
    # the exact points where integer arithmetic starts.

    # A binary seed/pool tensor Min'ed with a uint8 colour label is already a
    # binary occupancy mask.  This removes both 11x11 Clip tensors exactly.
    replacements = {
        "safe_name_116": "safe_name_115_4d",
        "safe_name_430": "safe_name_429_4d",
    }
    for node in nodes:
        node.input[:] = [replacements.get(x, x) for x in node.input]
        if node.output and node.output[0] in {"safe_name_119", "safe_name_434"}:
            node.op_type = "Min"
    nodes = [
        node for node in nodes
        if not (node.op_type == "Clip" and node.output and node.output[0] in replacements)
    ]

    # The allowed row/column projections now reduce the rank-4 label patches.
    for node in nodes:
        if node.output and node.output[0] == "ana_safe_name_123_allowed":
            del node.attribute[:]
            node.attribute.extend([
                helper.make_attribute("axes", [0, 1, 2]),
                helper.make_attribute("keepdims", 0),
            ])
        elif node.output and node.output[0] == "ana_safe_name_467_allowed":
            del node.attribute[:]
            node.attribute.extend([
                helper.make_attribute("axes", [0, 1, 3]),
                helper.make_attribute("keepdims", 0),
            ])

    # Keep the dynamic crop rank-4 and Pad only its spatial dimensions.  This
    # removes a full 11x11 Reshape materialisation per source branch.
    for stem in ("compact1", "compact2"):
        pads16 = f"{stem}_pads16"
        for node in nodes:
            if node.output and node.output[0] == pads16:
                neg_r, neg_c, end_r, end_c = list(node.input)
                node.input[:] = [
                    "vec_f16_zero1", "vec_f16_zero1", neg_r, neg_c,
                    "vec_f16_zero1", "vec_f16_zero1", end_r, end_c,
                ]
    for node in nodes:
        if node.op_type == "Pad" and node.output and node.output[0] == "compact1_raw":
            node.input[0] = "safe_name_115_4d"
        elif node.op_type == "Pad" and node.output and node.output[0] == "compact2_raw":
            node.input[0] = "safe_name_429_4d"
    nodes = [
        node for node in nodes
        if not (node.op_type == "Reshape" and node.output and node.output[0] in {
            "safe_name_115", "safe_name_429",
        })
    ]

    # UINT8 QLinearConv with an all-ones length-11 kernel is an exact compact
    # projection count.  It replaces four 11-element float16 Cast tensors.
    count_pairs = {
        "safe_name_124": ("ana_safe_name_123", "safe_name_125"),
        "safe_name_227": ("ana_safe_name_148", "safe_name_228"),
        "safe_name_439": ("ana_safe_name_438", "safe_name_440"),
        "safe_name_529": ("ana_safe_name_467", "safe_name_530"),
    }
    rewritten = []
    skip_reduce = {out for _, out in count_pairs.values()}
    for node in nodes:
        if node.output and node.output[0] in count_pairs:
            source, final = count_pairs[node.output[0]]
            raw = final + "_u8_3d"
            cast3d = final + "_f16_3d"
            rewritten.extend([
                helper.make_node(
                    "QLinearConv",
                    [source, "las_qscale", "safe_name_30", "repair_ones11",
                     "las_qscale", "safe_name_30", "las_qscale", "safe_name_30"],
                    [raw],
                ),
                helper.make_node("Cast", [raw], [cast3d], to=TensorProto.FLOAT16),
                helper.make_node("Reshape", [cast3d, "safe_name_9"], [final]),
            ])
        elif node.output and node.output[0] in skip_reduce:
            continue
        else:
            rewritten.append(node)
    nodes = rewritten

    # Correct the few fixed annotations whose rank/shape changed.
    vi_by_name = {vi.name: vi for vi in model.graph.value_info}
    for name in ("compact1_pads16", "compact2_pads16"):
        vi = vi_by_name.get(name)
        if vi:
            vi.type.tensor_type.shape.dim[0].dim_value = 8
    for name in ("compact1_pads", "compact2_pads"):
        vi = vi_by_name.get(name)
        if vi:
            vi.type.tensor_type.shape.dim[0].dim_value = 8
    for name in ("compact1_raw", "compact2_raw"):
        vi = vi_by_name.get(name)
        if vi:
            old = [d.dim_value for d in vi.type.tensor_type.shape.dim]
            del vi.type.tensor_type.shape.dim[:]
            for dim in [1, 1] + old:
                vi.type.tensor_type.shape.dim.add().dim_value = dim

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    # Preserve the baseline's fixed annotations for dynamic Slice/Pad outputs;
    # the official scorer requires every intermediate dimension to be static.
    # Only the narrowed selection chain has changed dtype and must be inferred.
    existing = {x for node in nodes for x in node.output}
    changed = {
        "sparse_clone_first_vec", "sparse_clone_first",
        "sparse_clone_last_vec", "sparse_clone_last", "sparse_clone_pair",
        "sparse_source_first_vec", "sparse_source_first",
        "sparse_source_last_vec", "sparse_source_last", "sparse_source_pair",
    }
    kept = [vi for vi in model.graph.value_info if vi.name in existing and vi.name not in changed]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    # Initializers made dead by the exact rewrites still count as parameters.
    used = {x for node in model.graph.node for x in node.input if x}
    kept_init = [x for x in model.graph.initializer if x.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_init)
    return model


if __name__ == "__main__":
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(build(), OUTPUT)
    print(OUTPUT)
