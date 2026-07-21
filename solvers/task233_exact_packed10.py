#!/usr/bin/env python3
"""Pack task233's exact 20-level priority and color into one UINT8 LUT.

Generator invariants make sprite populations distinct.  The original priority
is ``population*5 + rotation_priority``.  Its equivalent compact rank is
``(population-3)*4 + rotation_priority`` in 1..24.  Encoding
``compact_rank*10 + color`` fits in UINT8 and preserves every comparison;
equal compact ranks necessarily refer to the same sprite/color.
"""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task233.onnx"
OUTPUT = Path(__file__).resolve().parent / "task233_exact_packed10.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)

    remove_outputs = {
        "rot_active", "source_color_u", "rot_colors", "rot_updates",
        "rot_updates_flat", "color_lut", "source_pop_u8",
        "source_rank_base_u8", "rot_rank", "rot_rank_updates",
        "rot_rank_updates_flat", "rank_lut", "hit_colors", "hit_rank",
        "keep_hit", "clean_hit_colors",
    }
    nodes = [node for node in nodes if not any(o in remove_outputs for o in node.output)]
    for node in nodes:
        node.input[:] = ["source_active_u" if x == "rot_active" else x for x in node.input]

    # rot_indices_flat remains shared with the single packed ScatterElements.
    insert_at = next(i for i, n in enumerate(nodes) if n.output and n.output[0] == "rot_indices_flat") + 1
    packed_build = [
        helper.make_node("Sub", ["source_pop4_u8", "three_u8"], ["rank_pop0"]),
        helper.make_node("Unsqueeze", ["rank_pop0", "ax1u"], ["rank_pop0_u"]),
        helper.make_node("Mul", ["rank_pop0_u", "four_u8"], ["rank_pop4"]),
        helper.make_node("Add", ["rank_pop4", "rot_priority_u8"], ["rank_compact"]),
        helper.make_node("Mul", ["rank_compact", "ten_u8"], ["rank_times10"]),
        helper.make_node("Unsqueeze", ["source_color", "ax1u"], ["source_color_u10"]),
        helper.make_node("Add", ["rank_times10", "source_color_u10"], ["rank_color"]),
        helper.make_node(
            "Where", ["source_active_u", "rank_color", "zero_u8"],
            ["rank_color_updates"]
        ),
        helper.make_node("Reshape", ["rank_color_updates", "shape20"], ["rank_color_flat"]),
        helper.make_node(
            "ScatterElements", ["zero513", "rot_indices_flat", "rank_color_flat"],
            ["rank_color_lut"], axis=0
        ),
    ]
    nodes[insert_at:insert_at] = packed_build

    # Insert the single lookup where the old color/rank lookup pair lived.
    target_at = next(i for i, n in enumerate(nodes) if n.output and n.output[0] == "tall_m2")
    nodes.insert(
        target_at,
        helper.make_node("Gather", ["rank_color_lut", "target_code"], ["hit_rank"], axis=0),
    )

    # selected_rank is the packed value at selected sprite locations.  Zero
    # remains zero; modulo ten directly recovers the original color, so the old
    # Greater+Where pair and the separate hit-color tensor disappear.
    color_at = next(i for i, n in enumerate(nodes) if n.output and n.output[0] == "paint")
    nodes.insert(
        color_at,
        helper.make_node("Mod", ["selected_rank", "ten_u8"], ["clean_hit_colors"]),
    )

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    kept_init = [x for x in model.graph.initializer if x.name != "rank5_u8"]
    kept_init.extend([
        numpy_helper.from_array(np.array(10, np.uint8), "ten_u8"),
    ])
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept_init)

    stale = remove_outputs | {"hit_rank"}
    kept_vi = [v for v in model.graph.value_info if v.name not in stale]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
