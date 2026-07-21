#!/usr/bin/env python3
"""Combine all fully public-validated equal-value initializer shape aliases."""

from pathlib import Path
import zipfile

import onnx


# drop_name -> keep_name.  Each individual mapping passed every available
# public example before being admitted here.
ALIASES = {
    36: {"one_i64": "one_i"},
    46: {"axis_one": "src_idx_head_axes"},
    66: {
        "safe_name_25": "safe_name_0",
        "safe_name_25_u8_subset": "safe_name_0_u8_scorepath",
    },
    76: {"fifteen_i64": "shape15"},
    89: {"zero_u8": "zero_u8_vec1"},
    96: {"zero_i32": "zero_index_vec_i32"},
    153: {"one_i64": "slice_start1"},
    157: {"safe_name_35": "safe_name_0", "safe_name_13": "safe_name_25"},
    165: {"zero_f": "zero_c1"},
    170: {"zero_u8": "zero_u8_vec"},
    191: {"axes1": "one_i64"},
    198: {"ax2s": "ax2", "ax3s": "s3"},
    208: {"col_coords30": "idx30", "one_i": "c_start", "zero_u8": "upd0"},
    216: {"ax1": "red_idx", "twentyv": "twenty"},
    219: {"k_143_i32": "k_126", "k_24": "k_13_i32"},
    255: {"safe_name_21": "safe_name_14"},
    269: {"unsq_axes": "ch0_idx"},
    270: {"axis1": "axis1_vec"},
    281: {"zero": "zero_11"},
    329: {"true_b": "scatter_updates_b"},
    368: {"u0": "padz"},
    379: {"u8_bg": "maxpool_u8_zero_0"},
    382: {"axis0": "row20_start"},
    387: {"idx0": "s0", "idx1": "ax1"},
}


if __name__ == "__main__":
    source = Path("submissions/submission_candidate_20260711_v17.zip")
    output = Path("solvers_shape_equiv_combined")
    output.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(source) as archive:
        for task, aliases in ALIASES.items():
            name = f"task{task:03d}.onnx"
            model = onnx.load_model_from_string(archive.read(name))
            for node in model.graph.node:
                node.input[:] = [aliases.get(value, value) for value in node.input]
            kept = [value for value in model.graph.initializer if value.name not in aliases]
            del model.graph.initializer[:]
            model.graph.initializer.extend(kept)
            onnx.checker.check_model(model, full_check=True)
            onnx.save(model, output / name)
            print(name, aliases)
