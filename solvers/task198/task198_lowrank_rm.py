#!/usr/bin/env python3
"""Build low-rank task198 room-weight variants for threshold-margin auditing."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v181_pool" / "task198.onnx"
OUTDIR = Path(__file__).resolve().parent / "lowrank"


def build(rank: int) -> Path:
    model = onnx.load(SOURCE)
    rm = next(x for x in model.graph.initializer if x.name == "rm32")
    array = numpy_helper.to_array(rm).astype(np.float64)
    matrix = array.reshape(21, 30)
    left, singular, right = np.linalg.svd(matrix, full_matrices=False)
    root = np.sqrt(singular[:rank])
    factor_u = (left[:, :rank] * root).reshape(3, 7, rank).astype(np.float32)
    factor_v = (root[:, None] * right[:rank]).astype(np.float32)

    room = next(node for node in model.graph.node if "room_score" in node.output)
    room.input[:] = ["input", "e0c", "act32", "rm_u", "rm_v", "rm_u", "rm_v"]
    equation = next(a for a in room.attribute if a.name == "equation")
    equation.s = b"bkhw,kc,d,dir,rh,djs,sw->bcij"

    model.graph.initializer.remove(rm)
    model.graph.initializer.extend(
        [
            numpy_helper.from_array(factor_u, "rm_u"),
            numpy_helper.from_array(factor_v, "rm_v"),
        ]
    )
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    output = OUTDIR / f"task198_r{rank}.onnx"
    onnx.save(model, output)
    return output


def main() -> None:
    OUTDIR.mkdir(exist_ok=True)
    for rank in range(4, 13):
        print(build(rank))


if __name__ == "__main__":
    main()
