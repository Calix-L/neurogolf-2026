#!/usr/bin/env python3
"""Use five top and five left comparisons per task017 period candidate."""

from pathlib import Path

import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "tmp_v207_pool" / "task017.onnx"
OUTPUT = Path(__file__).resolve().parent / "task017_seven_period_checks.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    graph = model.graph
    items = {i.name: i for i in graph.initializer}
    left = onnx.numpy_helper.to_array(items["pair_left"])
    right = onnx.numpy_helper.to_array(items["pair_right"])
    keep = [*range(7), *range(10, 17)]
    items["pair_left"].CopyFrom(numpy_helper.from_array(left[keep], "pair_left"))
    items["pair_right"].CopyFrom(numpy_helper.from_array(right[:, keep], "pair_right"))
    del graph.value_info[:]
    model = onnx.shape_inference.infer_shapes(model, strict_mode=True)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
