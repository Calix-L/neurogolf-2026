#!/usr/bin/env python3
"""Compress task349's protected width states from three channels to two."""

from pathlib import Path
import numpy as np
import onnx
from onnx import helper, numpy_helper

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v167_batch_exact" / "task349.onnx"
OUTPUT = Path(__file__).resolve().parent / "task349_protected_two_group.onnx"


def main() -> None:
    model = onnx.load(SOURCE)

    # Prefix codes for widths 2/4/6+ are 1/11/15.  The decreasing pair
    # increments (5,5 then 2,2) are gap-protected: after a missing pixel all
    # later positive mass is smaller than the missing current coefficient.
    # Channel one similarly encodes widths 8/10 as 1/15.  The preceding -128
    # rejects starts inside runs.
    detector = np.zeros((2, 1, 1, 12), np.int8)
    detector[:, 0, 0, 0] = -128
    detector[0, 0, 0, 1:7] = [127, 127, 5, 5, 2, 2]
    detector[1, 0, 0, 1:11] = [127] * 8 + [7, 7]
    detector_bias = np.asarray([-253, 1 - 8 * 127], np.int32)

    old = onnx.load(ROOT / "tmp_v98" / "task349.onnx")
    support = numpy_helper.to_array(next(
        x for x in old.graph.initializer if x.name == "halo_weight_i8"
    ))[0] != 0
    halo = np.zeros((1, 2, 11, 20), np.int8)
    levels0 = np.asarray([15, 2, 1], np.int8)
    levels1 = np.asarray([15, 1], np.int8)
    for row in range(11):
        for col in range(20):
            a = np.flatnonzero(support[:3, row, col])
            b = np.flatnonzero(support[3:, row, col])
            if a.size:
                halo[0, 0, row, col] = levels0[a[0]]
            if b.size:
                halo[0, 1, row, col] = levels1[b[0]]

    remove = {"direct_protected_w", "direct_protected_b", "direct_ring_halo_w", "ep3_halo_b"}
    kept = [x for x in model.graph.initializer if x.name not in remove]
    kept.extend([
        numpy_helper.from_array(detector, "protected2_w"),
        numpy_helper.from_array(detector_bias, "protected2_b"),
        numpy_helper.from_array(halo, "protected2_halo_w"),
        numpy_helper.from_array(np.asarray([-12], np.int32), "protected2_halo_b"),
    ])
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    for node in model.graph.node:
        if node.output == ["ep3_codes"]:
            node.input[3] = "protected2_w"
            node.input[8] = "protected2_b"
        elif node.output == ["halo_u8"]:
            node.input[3] = "protected2_halo_w"
            node.input[8] = "protected2_halo_b"
    del model.graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
