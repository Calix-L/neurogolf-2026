#!/usr/bin/env python3
"""Probe trimming unused terminal coordinates from task158 anchor search."""

from pathlib import Path
import sys

import onnx


HERE = Path(__file__).resolve().parent


def main():
    side = sys.argv[1].upper()
    if side not in {"R", "B", "BR"}:
        raise SystemExit("use R, B, or BR")
    model = onnx.load(HERE / "task158_tail_anchor_fold.onnx")
    graph = model.graph
    for output in ("diag_nb2", "diag_diff2"):
        node = next(node for node in graph.node if output in node.output)
        pads = next(attr for attr in node.attribute if attr.name == "pads")
        values = list(pads.ints)
        if "B" in side:
            values[2] -= 1
        if "R" in side:
            values[3] -= 1
        pads.ints[:] = values
    del graph.value_info[:]
    graph.value_info.append(
        onnx.helper.make_tensor_value_info("_fold_patch", onnx.TensorProto.UINT8,
                                           [1, 1, 3, 3])
    )
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    target = HERE / f"task158_anchor_crop_{side}.onnx"
    onnx.save(model, target)
    print(target)


if __name__ == "__main__":
    main()
