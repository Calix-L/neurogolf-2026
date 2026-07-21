#!/usr/bin/env python3
"""Repair the compact task118 solver's missing right-edge score column."""

from pathlib import Path

import numpy as np
import onnx
from onnx import numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task118_fast/task118_compact_baseline_repair.onnx"
OUTPUT = Path(__file__).resolve().parent / "task118_compact_right_edge.onnx"


def main() -> None:
    model = onnx.load(SOURCE)
    crop = model.graph.node[0]
    pads = next(attr for attr in crop.attribute if attr.name == "pads")
    # Preserve one more input column so a cross centered at the last legal
    # score-map column is detected and painted.
    pads.ints[:] = [0, 0, -5, -2]
    pad_tensor = next(x for x in model.graph.initializer if x.name == "pads_hw")
    pad_tensor.CopyFrom(
        numpy_helper.from_array(np.array([0, 0, 5, 2], np.int64), "pads_hw")
    )
    del model.graph.value_info[:]
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    print(OUTPUT)


if __name__ == "__main__":
    main()
