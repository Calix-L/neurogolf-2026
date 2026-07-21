#!/usr/bin/env python3
"""Move task074's orbit reduction before the full-grid uint8 cast.

The original graph casts all 900 projected labels and then reduces them to 136
dihedral orbits.  ScatterND(max) is exact in float as well, so reduce the float
labels first and cast only the 136 orbit values.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parent
SRC = ROOT / "tmp_v221_pool" / "task074.onnx"
OUT = ROOT / "tmp_fused_scatter_v221_task074" / "task074.onnx"


def main() -> None:
    model = onnx.load(SRC)
    old = list(model.graph.node)
    assert [node.op_type for node in old] == [
        "Conv",
        "Cast",
        "ScatterND",
        "GatherND",
        "Equal",
    ]
    assert old[2].input[2] == "color_u8" and old[2].output[0] == "orbit_colors"

    replacement = [
        old[0],
        helper.make_node(
            "ScatterND",
            ["base_f32", "orbit_indices", "color_f"],
            ["orbit_colors_f32"],
            reduction="max",
        ),
        helper.make_node("Cast", ["orbit_colors_f32"], ["orbit_colors"], to=2),
        old[3],
        old[4],
    ]
    del model.graph.node[:]
    model.graph.node.extend(replacement)

    kept = [item for item in model.graph.initializer if item.name != "base"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    model.graph.initializer.append(
        numpy_helper.from_array(np.zeros((136,), dtype=np.float32), "base_f32")
    )

    onnx.checker.check_model(model, full_check=True)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
