#!/usr/bin/env python3
"""Push task366's repeated coordinate casts before the three stamp branches.

The three branches form relative row/column coordinates from the same six
foreground and marker coordinates.  Those values are integers in [-29, 29],
so FLOAT16 represents every value and subtraction exactly.  Cast each shared
coordinate vector once, form each relative-coordinate vector directly in
FLOAT16, and restore only the two scalar anchors needed by the existing INT32
bounds path.  This removes the three repeated 6-element INT32 relative vectors
and their later widening/narrowing pairs without changing the index path.
"""

from pathlib import Path

import onnx
from onnx import TensorProto, helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v222_pool" / "task366.onnx"
OUT = Path(__file__).resolve().parent / "task366_shared_coords.onnx"


BRANCHES = (
    {
        "row_scalar": "f_crow_s264", "col_scalar": "f_ccol_s265",
        "rel_row": "f_reldr272", "rel_col": "f_reldc273",
        "rel_row_f16": "f_reldr272__agent_i16",
        "rel_col_f16": "f_reldc273__agent_i16",
        "dr": "f_dr0276", "dc": "f_dc0277",
        "ny": "f_nyc281", "nx": "f_nxc282",
        "ny_f16": "f_nyc281__agent_i16", "nx_f16": "f_nxc282__agent_i16",
    },
    {
        "row_scalar": "f_crow_s352", "col_scalar": "f_ccol_s353",
        "rel_row": "f_reldr360", "rel_col": "f_reldc361",
        "rel_row_f16": "f_reldr360__agent_i16",
        "rel_col_f16": "f_reldc361__agent_i16",
        "dr": "f_dr0364", "dc": "f_dc0365",
        "ny": "f_nyc369", "nx": "f_nxc370",
        "ny_f16": "f_nyc369__agent_i16", "nx_f16": "f_nxc370__agent_i16",
    },
    {
        "row_scalar": "f_crow_s440", "col_scalar": "f_ccol_s441",
        "rel_row": "f_reldr448", "rel_col": "f_reldc449",
        "rel_row_f16": "f_reldr448__agent_i16",
        "rel_col_f16": "f_reldc449__agent_i16",
        "dr": "f_dr0452", "dc": "f_dc0453",
        "ny": "f_nyc457", "nx": "f_nxc458",
        "ny_f16": "f_nyc457__agent_i16", "nx_f16": "f_nxc458__agent_i16",
    },
)


def main() -> None:
    model = onnx.load(SRC)
    by_output = {value: branch for branch in BRANCHES for value in (
        branch["rel_row"], branch["rel_col"], branch["dr"], branch["dc"]
    )}
    cast_by_input = {
        branch["rel_row"]: branch["rel_row_f16"] for branch in BRANCHES
    } | {
        branch["rel_col"]: branch["rel_col_f16"] for branch in BRANCHES
    }

    rebuilt = []
    for node in model.graph.node:
        output = node.output[0] if node.output else ""

        # The original late casts are either produced directly by a FLOAT16
        # relative subtraction or replaced by a FLOAT16 subtraction below.
        if node.op_type == "Cast" and node.input[0] in cast_by_input:
            # The corresponding FLOAT16 relative Sub already emits this name.
            continue

        if output in by_output:
            branch = by_output[output]
            if output in (branch["rel_row"], branch["rel_col"]):
                is_row = output == branch["rel_row"]
                scalar = branch["row_scalar"] if is_row else branch["col_scalar"]
                scalar_f16 = f"agent366_{scalar}_f16"
                rebuilt.extend([
                    helper.make_node("Cast", [scalar], [scalar_f16],
                                     to=TensorProto.FLOAT16,
                                     name=f"shared_coord_cast_{scalar}"),
                    helper.make_node(
                        "Sub",
                        ["agent366_fdy_f16" if is_row else "agent366_fdx_f16", scalar_f16],
                        [branch["rel_row_f16"] if is_row else branch["rel_col_f16"]],
                        name=f"shared_coord_rel_{output}_f16",
                    ),
                ])
            else:
                is_row = output == branch["dr"]
                anchor_f16 = f"agent366_{output}_f16"
                rebuilt.extend([
                    helper.make_node(
                        "Gather",
                        [branch["rel_row_f16"] if is_row else branch["rel_col_f16"],
                         node.input[1]],
                        [anchor_f16], axis=0,
                        name=f"shared_coord_anchor_{output}_f16",
                    ),
                    helper.make_node("Cast", [anchor_f16], [output],
                                     to=TensorProto.INT32,
                                     name=f"shared_coord_restore_{output}"),
                ])
            continue

        rebuilt.append(node)
        if output == "f_fdx211":
            rebuilt.extend([
                helper.make_node("Cast", ["f_fdy209"], ["agent366_fdy_f16"],
                                 to=TensorProto.FLOAT16),
                helper.make_node("Cast", ["f_fdx211"], ["agent366_fdx_f16"],
                                 to=TensorProto.FLOAT16),
            ])

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)

    stale = {branch[key] for branch in BRANCHES for key in ("rel_row", "rel_col")}
    kept = [item for item in model.graph.value_info if item.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept)
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
