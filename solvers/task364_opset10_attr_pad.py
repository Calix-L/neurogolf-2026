#!/usr/bin/env python3
"""Use opset-10's attribute Pad for task364's final zero expansion."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import helper, numpy_helper
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task364_deeper" / "task364_mod96_qpad.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_opset10_attr_pad.onnx"


def build() -> Path:
    model = onnx.load(SOURCE)
    nodes = []
    for raw in model.graph.node:
        if raw.output and raw.output[0] == "vp":
            nodes.append(helper.make_node(
                "Pad",
                ["v1"],
                ["vp"],
                mode="constant",
                pads=[0, 0, 0, 0, 0, 0, 10, 8],
                value=0.0,
            ))
        else:
            nodes.append(deepcopy(raw))
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    kept = [deepcopy(item) for item in model.graph.initializer if item.name != "qscale1"]
    # The QLinearConv weight is gone, so restore the shared Equal constant's
    # natural scalar shape without changing its single-parameter cost.
    one = next(item for item in kept if item.name == "one")
    one.CopyFrom(numpy_helper.from_array(np.asarray(1, dtype=np.uint8), "one"))
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    default_import = next(item for item in model.opset_import if item.domain == "")
    default_import.version = 10
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
