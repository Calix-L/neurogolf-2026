#!/usr/bin/env python3
"""Replace task364's parameterized zero Pad by an exact identity QLinearConv."""

from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx
from onnx import helper, numpy_helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task364_deep" / "task364_raw_hash_mod96.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_mod96_qpad.onnx"


def build() -> Path:
    model = onnx.load(SOURCE)
    nodes: list[onnx.NodeProto] = []
    for raw in model.graph.node:
        if raw.output and raw.output[0] == "vp":
            nodes.append(helper.make_node(
                "QLinearConv",
                ["v1", "qscale1", "zero", "one", "qscale1", "zero",
                 "qscale1", "zero"],
                ["vp"],
                pads=[0, 0, 10, 8],
            ))
        else:
            nodes.append(deepcopy(raw))
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    kept = [
        deepcopy(item) for item in model.graph.initializer
        if item.name not in {"compact_pads_0", "pad_axes_2_3"}
    ]
    kept.extend([
        numpy_helper.from_array(np.asarray(1, dtype=np.float32), "qscale1"),
    ])
    one = next(item for item in kept if item.name == "one")
    one.CopyFrom(numpy_helper.from_array(
        np.ones((1, 1, 1, 1), dtype=np.uint8), "one"
    ))
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
