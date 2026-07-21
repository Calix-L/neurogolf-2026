#!/usr/bin/env python3
"""Remove task138's materialized bbox before consuming its subregions.

Every consumer of ``bbox_color`` is rebased onto ``color_grid``.  The border
views are also reused for the three one-pixel orientation probes, avoiding the
old full-width ``side_probe_row`` temporary.
"""

from __future__ import annotations

from pathlib import Path

import onnx
from onnx import TensorProto, helper, shape_inference

from solvers.opt_common import fast_cost


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "tmp_v215_pool" / "task138.onnx"
OUTDIR = ROOT / "tmp_shape_chain_v215_task138"
OUTPUT = OUTDIR / "task138.onnx"


def node(op: str, inputs: list[str], outputs: list[str], **attrs):
    return helper.make_node(op, inputs, outputs, **attrs)


def main() -> None:
    model = onnx.load(SOURCE)
    old = list(model.graph.node)
    old_types = {vi.name: vi.type for vi in model.graph.value_info}

    # Keep bbox discovery, but not node 28, which materialized bbox_color.
    new = list(old[:28])
    new.extend(old[29:32])  # core relative ends

    # Convert relative bbox coordinates to absolute color_grid coordinates.
    new.extend(
        [
            node("Add", ["bbox_row_start", "i32_one"], ["abs_inner_row_start"]),
            node("Add", ["bbox_col_start", "i32_one"], ["abs_inner_col_start"]),
            node("Add", ["bbox_row_start", "core_row_end"], ["abs_core_row_end"]),
            node("Add", ["bbox_col_start", "core_col_end"], ["abs_core_col_end"]),
            node(
                "Concat",
                ["abs_inner_row_start", "abs_inner_col_start"],
                ["core_abs_starts"],
                axis=0,
            ),
            node(
                "Concat",
                ["abs_core_row_end", "abs_core_col_end"],
                ["core_abs_ends"],
                axis=0,
            ),
            node(
                "Slice",
                ["color_grid", "core_abs_starts", "core_abs_ends", "slice_axes23"],
                ["core_color"],
            ),
        ]
    )
    new.append(old[33])  # active_color_4

    # Four border views directly from color_grid.  Their coordinates are the
    # exact composition of the removed outer Slice and the old inner views.
    new.extend(
        [
            node(
                "Concat",
                ["abs_inner_row_start", "bbox_col_start"],
                ["left_abs_starts"],
                axis=0,
            ),
            node(
                "Concat",
                ["abs_core_row_end", "abs_inner_col_start"],
                ["left_abs_ends"],
                axis=0,
            ),
            node(
                "Slice",
                ["color_grid", "left_abs_starts", "left_abs_ends", "slice_axes23"],
                ["left_border"],
            ),
            node(
                "Concat",
                ["abs_inner_row_start", "abs_core_col_end"],
                ["right_abs_starts"],
                axis=0,
            ),
            node(
                "Concat",
                ["abs_core_row_end", "bbox_col_end"],
                ["right_abs_ends"],
                axis=0,
            ),
            node(
                "Slice",
                ["color_grid", "right_abs_starts", "right_abs_ends", "slice_axes23"],
                ["right_border"],
            ),
            node(
                "Concat",
                ["abs_inner_row_start", "bbox_col_end"],
                ["top_abs_ends"],
                axis=0,
            ),
            node(
                "Slice",
                ["color_grid", "bbox_starts", "top_abs_ends", "slice_axes23"],
                ["top_border"],
            ),
            node(
                "Concat",
                ["abs_core_row_end", "bbox_col_start"],
                ["bottom_abs_starts"],
                axis=0,
            ),
            node(
                "Slice",
                ["color_grid", "bottom_abs_starts", "bbox_ends", "slice_axes23"],
                ["bottom_border"],
            ),
            node("Gather", ["top_border", "i32_one"], ["top_color_4"], axis=3),
            node("Gather", ["left_border", "i32_zero"], ["left_color_4"], axis=2),
            node("Gather", ["right_border", "i32_zero"], ["right_color_4"], axis=2),
        ]
    )

    # Orientation flags and directional fills keep their original equations.
    new.extend(old[38:47])
    new.extend(old[47:50])
    new.append(node("Concat", ["left_border", "fill_core", "right_border"],
                    ["bbox_middle"], axis=3))
    new.append(node("Concat", ["top_border", "bbox_middle", "bottom_border"],
                    ["color_grid_out"], axis=2))
    new.extend(old[60:])

    del model.graph.node[:]
    model.graph.node.extend(new)

    used = {name for nd in model.graph.node for name in nd.input if name}
    kept_initializers = [init for init in model.graph.initializer if init.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_initializers)

    # Drop stale information about bbox_color, then infer the rewritten graph.
    del model.graph.value_info[:]
    model = shape_inference.infer_shapes(model, strict_mode=False)
    # Dynamic Slice shape inference cannot rediscover the task's fixed ARC-GEN
    # extents. Restore the source model's known types for surviving values so
    # fast_cost still charges every actual intermediate tensor.
    produced = {name for nd in model.graph.node for name in nd.output if name}
    changed_shape = {"top_color_4"}
    for vi in model.graph.value_info:
        if vi.name in produced and vi.name in old_types and vi.name not in changed_shape:
            vi.type.CopyFrom(old_types[vi.name])
    onnx.checker.check_model(model)

    OUTDIR.mkdir(exist_ok=True)
    onnx.save(model, OUTPUT)
    print(f"{SOURCE}: {fast_cost(SOURCE.read_bytes())}")
    print(f"{OUTPUT}: {fast_cost(OUTPUT.read_bytes())}")


if __name__ == "__main__":
    main()
