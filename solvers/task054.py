#!/usr/bin/env python3
"""Push scalar coordinate casts down and remove one task054 Flatten."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v227_exact_pads_coords" / "task054.onnx"
OUT = Path(__file__).resolve().parent / "task054_scalar_casts_scatter_shape.onnx"


def reshape_then_cast(node: onnx.NodeProto, source: str, narrow: str) -> list[onnx.NodeProto]:
    reshape = onnx.NodeProto()
    reshape.CopyFrom(node)
    reshape.input[0] = source
    reshape.output[0] = narrow
    return [
        reshape,
        helper.make_node(
            "Cast", [narrow], [node.output[0]], to=TensorProto.INT64,
            name=f"task054_restore_{node.output[0]}_i64",
        ),
    ]


def main() -> None:
    model = onnx.load(SRC)
    model.graph.initializer.append(numpy_helper.from_array(
        np.asarray([1, 1, 4, 3], np.int64), "task054_direct_scatter_shape"
    ))

    # The first three full-shape Casts only feed one-element Reshapes.  Their
    # INT64 outputs are therefore delayed until after the narrow UINT8 view.
    removed_cast_outputs = {"selected_ref_row_i64", "selected_ref_col_i64", "ref_r0_i64"}
    reshape_sources = {
        "safe_name_146": ("safe_name_144", "task054_selected_row_u8"),
        "safe_name_147": ("safe_name_145", "task054_selected_col_u8"),
        "safe_name_150": ("safe_name_148", "task054_probe_row_u8"),
        "safe_name_151": ("safe_name_149", "task054_probe_col_u8"),
        "safe_name_161": ("ref_r0", "task054_ref_r0_u8"),
    }

    rebuilt = []
    for node in model.graph.node:
        output = node.output[0] if node.output else ""
        if output in removed_cast_outputs:
            continue

        if output in ("safe_name_148", "safe_name_149"):
            # Original operation is INT64 Add(x, -1). The selected coordinate
            # is at least two, so exact UINT8 subtraction cannot underflow.
            source = "safe_name_144" if output == "safe_name_148" else "safe_name_145"
            rebuilt.append(helper.make_node(
                "Sub", [source, "safe_name_3"], [output],
                name=f"task054_narrow_{output}_minus_one",
            ))
            continue

        if output in reshape_sources:
            source, narrow = reshape_sources[output]
            rebuilt.extend(reshape_then_cast(node, source, narrow))
            continue

        if output == "safe_name_310":
            rebuilt.extend([
                node,
                helper.make_node(
                    "Reshape", ["safe_name_310", "task054_direct_scatter_shape"],
                    ["task054_direct_scatter_indices"],
                    name="task054_direct_scatter_indices_4d",
                ),
            ])
            continue

        if output == "safe_name_307":
            # With indices shaped [1,1,4,3], ScatterND expects updates shaped
            # [1,1,4,30], exactly the existing direct_h_paint tensor.
            continue

        if output == "safe_name_311":
            clone = onnx.NodeProto()
            clone.CopyFrom(node)
            clone.input[1] = "task054_direct_scatter_indices"
            clone.input[2] = "direct_h_paint"
            rebuilt.append(clone)
            continue

        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    used = {name for node in model.graph.node for name in node.input if name}
    kept = [item for item in model.graph.initializer if item.name in used]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
