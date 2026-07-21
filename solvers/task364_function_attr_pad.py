#!/usr/bin/env python3
"""Probe a local function using the opset-2 attribute form of Pad."""

from copy import deepcopy
from pathlib import Path

import onnx
from onnx import helper


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "solvers_agent_task364_deeper" / "task364_mod96_qpad.onnx"
OUTPUT = Path(__file__).resolve().parent / "task364_function_attr_pad.onnx"
DOMAIN = "local.neurogolf"


def build() -> Path:
    model = onnx.load(SOURCE)
    nodes = []
    for raw in model.graph.node:
        if raw.output and raw.output[0] == "vp":
            nodes.append(helper.make_node("AttributePad", ["v1"], ["vp"], domain=DOMAIN))
        else:
            nodes.append(deepcopy(raw))
    del model.graph.node[:]
    model.graph.node.extend(nodes)

    kept = [deepcopy(item) for item in model.graph.initializer if item.name != "qscale1"]
    del model.graph.initializer[:]
    model.graph.initializer.extend(kept)

    if not any(item.domain == DOMAIN for item in model.opset_import):
        model.opset_import.append(helper.make_opsetid(DOMAIN, 1))
    function = helper.make_function(
        DOMAIN,
        "AttributePad",
        ["X"],
        ["Y"],
        [helper.make_node(
            "Pad", ["X"], ["Y"], pads=[0, 0, 0, 0, 0, 0, 10, 8], value=0.0
        )],
        [helper.make_opsetid("", 2)],
    )
    del model.functions[:]
    model.functions.extend([function])
    onnx.checker.check_model(model, full_check=True)
    onnx.save(model, OUTPUT)
    return OUTPUT


if __name__ == "__main__":
    print(build())
