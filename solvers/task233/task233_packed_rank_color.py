#!/usr/bin/env python3
"""Pack task233 population rank and color into one UINT8 dynamic LUT."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v98" / "task233.onnx"
OUTPUT = Path(__file__).resolve().parent / "task233_packed_rank_color.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    nodes = list(model.graph.node)
    initializers = list(model.graph.initializer)

    # Replace the two 512-entry LUT construction branches with one packed LUT.
    remove_outputs = {
        "source_color_u", "rot_colors", "rot_updates", "rot_updates_flat", "color_lut",
        "source_pop_u8", "source_rank_base_u8", "rot_rank", "rot_rank_updates",
        "rot_rank_updates_flat", "rank_lut", "rot_active",
    }
    nodes = [n for n in nodes if not any(o in remove_outputs for o in n.output)]
    for node in nodes:
        node.input[:] = ["source_active_u" if x == "rot_active" else x for x in node.input]
    insert_at = next(i for i, n in enumerate(nodes) if n.output and n.output[0] == "rot_indices_flat") + 1
    packed_nodes = [
        helper.make_node("Mul", ["source_pop4_u8", "sixteen_u8"], ["packed_rank_base"]),
        helper.make_node("Add", ["packed_rank_base", "source_color"], ["source_rank_color"]),
        helper.make_node("Unsqueeze", ["source_rank_color", "ax1u"], ["source_rank_color_u"]),
        # zero4 supplies the [4] rotation dimension; condition and payload
        # broadcast from [5,1] to [5,4] without either old Expand tensor.
        helper.make_node(
            "Where", ["source_active_u", "source_rank_color_u", "zero4_u8"],
            ["rot_rank_color_updates"]
        ),
        helper.make_node("Reshape", ["rot_rank_color_updates", "shape20"], ["rot_rank_color_flat"]),
        helper.make_node(
            "ScatterElements", ["zero513", "rot_indices_flat", "rot_rank_color_flat"],
            ["rank_color_lut"], axis=0
        ),
    ]
    nodes[insert_at:insert_at] = packed_nodes

    gather_at = next(i for i, n in enumerate(nodes) if n.output and n.output[0] == "hit_colors")
    assert nodes[gather_at + 1].output[0] == "hit_rank"
    nodes[gather_at:gather_at + 2] = [
        helper.make_node("Gather", ["rank_color_lut", "target_code"], ["hit_rank_color"], axis=0),
        helper.make_node("Mod", ["hit_rank_color", "sixteen_u8"], ["hit_colors"]),
        helper.make_node("Div", ["hit_rank_color", "sixteen_u8"], ["hit_rank"]),
    ]

    del model.graph.node[:]
    model.graph.node.extend(nodes)

    # Replace coordinate constants by I32 and add one four-rotation zero vector.
    kept = [x for x in initializers if x.name not in {"rank5_u8", "rot_priority_u8"}]
    kept.extend([
        numpy_helper.from_array(np.zeros(4, np.uint8), "zero4_u8"),
    ])
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    # Preserve the manually asserted dynamic-crop shapes but discard stale
    # annotations for replaced values and change the narrowed coordinate chain.
    removed = remove_outputs | {"hit_colors", "hit_rank"}
    kept_vi = [v for v in model.graph.value_info if v.name not in removed]
    del model.graph.value_info[:]
    model.graph.value_info.extend(kept_vi)
    onnx.checker.check_model(model, full_check=True)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
