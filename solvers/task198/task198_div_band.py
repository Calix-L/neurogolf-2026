#!/usr/bin/env python3
"""Replace task198's dense family/coordinate band table with integer division."""

from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v181_pool" / "task198.onnx"
OUTPUT = Path(__file__).resolve().parent / "task198.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    band = next(x for x in model.graph.initializer if x.name == "band")
    expected = np.vstack(
        [np.minimum(np.arange(30) // pitch, 6 - family) for family, pitch in enumerate((4, 5, 6))]
    ).astype(np.int32)
    if not np.array_equal(numpy_helper.to_array(band), expected):
        raise RuntimeError("unexpected task198 band table")

    nodes = []
    for node in model.graph.node:
        if node.op_type == "Gather" and list(node.input) == ["band", "fam_s"] and list(node.output) == ["rb"]:
            nodes.extend(
                [
                    helper.make_node("Gather", ["pitches", "fam_s"], ["pitch"], axis=0),
                    helper.make_node("Div", ["band_coord", "pitch"], ["rb"]),
                ]
            )
        else:
            nodes.append(node)

    del model.graph.node[:]
    model.graph.node.extend(nodes)
    model.graph.initializer.remove(band)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(np.array([4, 5, 6], dtype=np.int32), "pitches"),
            numpy_helper.from_array(
                np.minimum(np.arange(30), 27).astype(np.int32), "band_coord"
            ),
        ]
    )

    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
