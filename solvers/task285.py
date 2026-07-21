#!/usr/bin/env python3
"""Exact small-integer contractions for task285's seed geometry."""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "tmp_v227_exact_pads_coords" / "task285.onnx"
OUT = Path(__file__).resolve().parent / "task285_small_integer_contractions.onnx"


def main() -> None:
    model = onnx.load(SRC)

    # The 8x4 matrix contains only -1/0/1.  Unit-scale QLinearMatMul therefore
    # evaluates the integer contraction exactly and safely into INT8.
    mt = next(item for item in model.graph.initializer if item.name == "MT")
    mt.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(mt).astype(np.int8), "MT"))
    model.graph.initializer.extend([
        numpy_helper.from_array(np.asarray(1.0, np.float32), "task285_qscale"),
        numpy_helper.from_array(np.asarray(0, np.int8), "task285_qzero"),
        # Affine homogeneous coordinate. All downstream values are exact small
        # integers, so the batched FLOAT16 MatMul has no rounding ambiguity.
        numpy_helper.from_array(np.ones((3, 9, 1), np.float16), "task285_ones"),
    ])

    # var2 is [3,1].  Removing its Reshape is exact if the singleton dimension
    # is removed from WLUT: Gather([4,5,9], [3,1]) -> [3,1,5,9].
    wlut = next(item for item in model.graph.initializer if item.name == "WLUT")
    wlut.CopyFrom(numpy_helper.from_array(
        numpy_helper.to_array(wlut).reshape(4, 5, 9), "WLUT"
    ))

    rebuilt = []
    for node in model.graph.node:
        output = node.output[0] if node.output else ""

        if output == "seedT":
            # QLinearMatMul consumes the preceding INT8 Transpose directly.
            continue

        if output == "E":
            rebuilt.extend([
                helper.make_node(
                    "QLinearMatMul",
                    ["v133_285_seedT_precast", "task285_qscale", "task285_qzero",
                     "MT", "task285_qscale", "task285_qzero",
                     "task285_qscale", "task285_qzero"],
                    ["task285_E_i8"], name="task285_exact_integer_seed_matmul",
                ),
                helper.make_node(
                    "Cast", ["task285_E_i8"], ["E"],
                    to=TensorProto.FLOAT16, name="task285_seed_geometry_to_f16",
                ),
            ])
            continue

        if output == "var":
            continue

        if output == "woff":
            clone = onnx.NodeProto()
            clone.CopyFrom(node)
            clone.input[1] = "var2"
            rebuilt.append(clone)
            continue

        if output in ("tA", "tB"):
            continue

        if output == "t3":
            rebuilt.extend([
                helper.make_node(
                    "Add", ["gam", "a3"], ["task285_affine_bias"],
                    name="task285_affine_bias_add",
                ),
                helper.make_node(
                    "Concat", ["K", "II", "task285_ones"],
                    ["task285_affine_features"], axis=2,
                    name="task285_affine_feature_concat",
                ),
                helper.make_node(
                    "Concat", ["alpha", "beta", "task285_affine_bias"],
                    ["task285_affine_coefficients"], axis=1,
                    name="task285_affine_coefficient_concat",
                ),
                helper.make_node(
                    "MatMul", ["task285_affine_features", "task285_affine_coefficients"],
                    ["t3"], name="task285_exact_affine_matmul",
                ),
            ])
            continue

        rebuilt.append(node)

    del model.graph.node[:]
    model.graph.node.extend(rebuilt)
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUT)
    print(OUT)


if __name__ == "__main__":
    main()
